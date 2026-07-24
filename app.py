"""메뉴Talk Streamlit 진입점.

3단계: 사이드바(식이 프로필)/메인 화면(메뉴판 업로드 -> 위험도 배지 -> 대안 추천 ->
현지어 주문 문장) 레이아웃 구성. 여행 중 급하게 확인하는 상황을 고려해 큰 배지와
명확한 색상, 최소 스크롤을 우선한다.
"""

import hashlib

import streamlit as st
from dotenv import load_dotenv

from knowledge_base import get_or_build_vector_store
from models import DietProfile, OrderLineItem, RiskAssessment
from order_generator import generate_order_sentence
from profile import (
    ALLERGEN_CATEGORIES,
    DIET_TYPE_LABELS,
    NATIONALITY_LANGUAGES,
    expand_allergy_labels,
    save_profile_to_session,
)
from rag_search import get_dish_info
from recommender import build_alternative_suggestion
from risk_checker import assess_risk
from vision import extract_menu_items

load_dotenv()

st.set_page_config(page_title="메뉴Talk", page_icon="🍽️", layout="centered")

DATA_PATH = "data/sample_dishes.json"
INDEX_PATH = "data/faiss_index"

RISK_BADGE = {"safe": "🟢 안전", "caution": "🟡 주의", "danger": "🔴 위험"}
DISCLAIMER = (
    "⚠️ 본 정보는 참고용이며, 최종 확인은 반드시 점원이나 현지 정보를 통해 "
    "직접 하시기 바랍니다. 알레르기 등 안전과 직결된 사항은 이 앱만 믿지 마세요."
)


@st.cache_resource
def _load_vector_store():
    return get_or_build_vector_store(DATA_PATH, INDEX_PATH)


def render_sidebar() -> tuple[DietProfile, str]:
    """사이드바에서 국적/알레르기/식성/맵기를 입력받아 (DietProfile, 사용자 언어)를 반환한다."""
    st.sidebar.header("내 정보")

    nationality = st.sidebar.selectbox(
        "국적 (주문 문장 뜻 설명 언어)",
        options=list(NATIONALITY_LANGUAGES.keys()),
        key="nationality",
    )
    user_language = NATIONALITY_LANGUAGES[nationality]

    st.sidebar.header("내 식이 프로필")

    selected_allergy_labels = st.sidebar.multiselect(
        "알레르기 (해당 사항 모두 선택)",
        options=list(ALLERGEN_CATEGORIES.keys()),
        key="allergy_labels",
    )
    custom_avoid_raw = st.sidebar.text_input(
        "추가로 피하고 싶은 재료 (쉼표로 구분, 영문 권장)",
        key="custom_avoid_raw",
        help="예: cilantro, msg",
    )
    diet_type = st.sidebar.radio(
        "식성",
        options=list(DIET_TYPE_LABELS.keys()),
        format_func=lambda key: DIET_TYPE_LABELS[key],
        key="diet_type",
    )
    spice_sensitivity = st.sidebar.slider(
        "맵기 허용 수준",
        0,
        5,
        2,
        key="spice_sensitivity",
        help="0 = 매운맛에 매우 민감, 5 = 매운맛 선호",
    )

    profile = DietProfile(
        allergies=expand_allergy_labels(selected_allergy_labels),
        custom_avoid_ingredients=[c.strip() for c in custom_avoid_raw.split(",") if c.strip()],
        diet_type=diet_type,
        spice_sensitivity=spice_sensitivity,
    )
    save_profile_to_session(profile)
    return profile, user_language


def _analyze_menu_image(uploaded_file) -> None:
    """업로드된 이미지를 분석해 세션에 캐시한다.

    Vision 인식과 RAG 검색은 API 호출 비용이 들기 때문에, 같은 파일이면
    재분석하지 않고 캐시를 재사용한다. 위험도 판정은 프로필에 따라 달라지므로
    캐시하지 않고 매 렌더링마다 새로 계산한다.
    """
    file_bytes = uploaded_file.getvalue()
    file_key = hashlib.md5(file_bytes).hexdigest()

    cache = st.session_state.get("menu_cache")
    if cache is not None and cache["file_key"] == file_key:
        return

    temp_path = f"_uploaded_{uploaded_file.name}"
    with open(temp_path, "wb") as f:
        f.write(file_bytes)

    with st.spinner("메뉴판 인식 중..."):
        try:
            menu_items = extract_menu_items(temp_path)
        except RuntimeError as exc:
            st.error(str(exc))
            menu_items = []

    dish_infos = []
    if menu_items:
        try:
            vector_store = _load_vector_store()
            with st.spinner("요리 정보 검색 중..."):
                for item in menu_items:
                    dish_infos.append(get_dish_info(item, vector_store))
        except Exception as exc:  # noqa: BLE001 - API 키/네트워크 오류 등을 화면에 안전하게 표시
            st.error(f"요리 정보를 가져오는 중 오류가 발생했습니다: {exc}")
            menu_items = []
            dish_infos = []

    st.session_state["menu_cache"] = {
        "file_key": file_key,
        "menu_items": menu_items,
        "dish_infos": dish_infos,
    }
    # 새 메뉴판을 업로드하면 이전 위험 확인(acknowledge) 상태는 초기화한다.
    st.session_state["acknowledged"] = {}
    st.session_state.pop("last_order", None)
    st.session_state.pop("last_order_indices", None)


def _acknowledgment_key(idx: int, assessment: RiskAssessment) -> str:
    """위험 확인(acknowledge) 상태를 저장할 키를 만든다.

    idx뿐 아니라 위험 사유(reasons)까지 키에 포함시켜서, 프로필이 바뀌어 같은
    항목의 위험 사유가 달라지면(예: 새우 알레르기 -> 비건 위반) 이전에 체크했던
    확인 상태가 자동으로 무효화되고 사용자가 새 사유에 대해 다시 확인하도록 한다.
    """
    content = f"{idx}|{assessment.menu_item.dish_name}|{'|'.join(assessment.reasons)}"
    return hashlib.md5(content.encode()).hexdigest()


def render_menu_analysis(profile: DietProfile) -> list[RiskAssessment]:
    """캐시된 메뉴 항목에 대해 위험도를 판정하고 카드 형태로 표시한다."""
    cache = st.session_state["menu_cache"]
    menu_items = cache["menu_items"]
    dish_infos = cache["dish_infos"]

    assessments = [assess_risk(item, dish, profile) for item, dish in zip(menu_items, dish_infos)]

    st.subheader("메뉴 분석 결과")
    acknowledged_map = st.session_state.setdefault("acknowledged", {})

    for idx, assessment in enumerate(assessments):
        with st.container(border=True):
            price_text = f" · {assessment.menu_item.price}" if assessment.menu_item.price else ""
            st.markdown(f"#### {RISK_BADGE[assessment.level]}  {assessment.menu_item.dish_name}{price_text}")

            if assessment.dish_info and assessment.dish_info.source == "llm_inference":
                st.caption("ⓘ 지식베이스에 없는 메뉴라 AI가 추정한 정보입니다 (신뢰도 낮음)")

            for reason in assessment.reasons:
                st.write(f"- {reason}")

            if assessment.level != "safe":
                suggestion = build_alternative_suggestion(assessment, assessments, profile)
                if suggestion.alternative_dish_name:
                    st.info(f"💡 대안 메뉴: **{suggestion.alternative_dish_name}**")
                if suggestion.customization_request:
                    st.info(f"💬 커스터마이징 요청: {suggestion.customization_request}")

            if assessment.level == "danger":
                ack_key = _acknowledgment_key(idx, assessment)
                acknowledged_map[ack_key] = st.checkbox(
                    "⚠️ 위험 요소를 확인했습니다. 그래도 주문 후보에 포함할게요.",
                    value=acknowledged_map.get(ack_key, False),
                    key=f"ack_{ack_key}",
                )

    return assessments


def render_order_section(
    assessments: list[RiskAssessment],
    profile: DietProfile,
    user_language: str,
) -> None:
    """주문할 메뉴(2개 이상 가능)를 선택하고 현지어 주문 문장 + 뜻/발음을 생성/표시한다."""
    acknowledged_map = st.session_state.get("acknowledged", {})
    selectable_indices = [
        idx
        for idx, a in enumerate(assessments)
        if a.level != "danger" or acknowledged_map.get(_acknowledgment_key(idx, a), False)
    ]

    if not selectable_indices:
        st.warning("주문 가능한 메뉴가 없습니다. 위험 항목을 확인하거나 다른 메뉴판을 시도해주세요.")
        return

    st.subheader("주문할 메뉴 선택 (2개 이상도 함께 주문 가능)")

    def _format_option(i: int) -> str:
        item = assessments[i].menu_item
        return f"{item.dish_name} ({item.price})" if item.price else item.dish_name

    selected_indices = st.multiselect(
        "메뉴",
        options=selectable_indices,
        format_func=_format_option,
        key="selected_menu_indices",
    )
    target_language = st.text_input("현지어 (예: Thai, Japanese, Vietnamese)", "Thai")

    if not selected_indices:
        st.info("주문할 메뉴를 1개 이상 선택해주세요.")
        return

    items: list[OrderLineItem] = []
    for idx in selected_indices:
        assessment = assessments[idx]
        default_requests: list[str] = []
        if assessment.level != "safe":
            suggestion = build_alternative_suggestion(assessment, assessments, profile)
            if suggestion.customization_request:
                default_requests.append(suggestion.customization_request)
        items.append(OrderLineItem(dish_name=assessment.menu_item.dish_name, requests=default_requests))

    if st.button("현지어 주문 문장 생성", type="primary"):
        try:
            with st.spinner("주문 문장 생성 중..."):
                order = generate_order_sentence(items, target_language, user_language)
            st.session_state["last_order"] = order
            st.session_state["last_order_indices"] = sorted(selected_indices)
        except Exception as exc:  # noqa: BLE001 - API 키/네트워크 오류 등을 화면에 안전하게 표시
            st.error(f"주문 문장 생성에 실패했습니다: {exc}")

    # 현재 선택된 메뉴 조합과 마지막으로 생성한 조합이 다르면(재생성 전) 이전 문장을 숨긴다.
    if st.session_state.get("last_order_indices") == sorted(selected_indices) and "last_order" in st.session_state:
        order = st.session_state["last_order"]
        st.markdown("### 📱 이 화면을 점원에게 보여주세요")
        st.markdown(
            "<div style='font-size:1.8rem; font-weight:700; text-align:center; "
            "padding:24px; border:2px solid currentColor; border-radius:12px; "
            "line-height:1.5;'>"
            f"{order.sentence}"
            "</div>",
            unsafe_allow_html=True,
        )
        if order.meaning:
            st.markdown(f"**뜻 ({user_language}):** {order.meaning}")
        if order.pronunciation:
            st.markdown(f"**발음 (영어 표기):** {order.pronunciation}")


def main() -> None:
    st.title("🍽️ 메뉴Talk")
    st.warning(DISCLAIMER)

    profile, user_language = render_sidebar()

    uploaded_file = st.file_uploader("메뉴판 이미지를 업로드하세요", type=["jpg", "jpeg", "png"])
    if uploaded_file is None:
        return

    _analyze_menu_image(uploaded_file)

    cache = st.session_state["menu_cache"]
    if not cache["menu_items"]:
        st.error("메뉴 항목을 인식하지 못했습니다. 다른 사진으로 다시 시도해주세요.")
        return

    assessments = render_menu_analysis(profile)
    render_order_section(assessments, profile, user_language)


if __name__ == "__main__":
    main()
