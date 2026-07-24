"""사용자 식이 프로필(알레르기/식성/맵기) 관리 (PRD 5.2)."""

import streamlit as st

from models import DietProfile

# UI에 노출되는 한글 알레르기 카테고리 -> 지식베이스 매칭에 쓰이는 영문 키워드.
# 지식베이스(data/*.json)와 LLM 추론 결과의 allergens/base_ingredients가 영문으로
# 기록되므로, 한글 카테고리를 그대로 매칭하면 절대 걸리지 않는다 (risk_checker.py
# check_allergen_match는 단순 부분 문자열 대조이기 때문). 이 매핑이 그 간극을 메운다.
ALLERGEN_CATEGORIES: dict[str, list[str]] = {
    "갑각류": ["shellfish", "shrimp", "crab", "lobster", "oyster"],
    "견과류": ["peanut", "nut", "almond", "cashew", "walnut"],
    "유제품": ["dairy", "milk", "cheese", "butter", "cream"],
    "글루텐": ["gluten", "wheat", "flour"],
    "계란": ["egg"],
    "대두": ["soy", "soybean"],
    "생선": ["fish"],
    "참깨": ["sesame"],
}

DIET_TYPE_LABELS: dict[str, str] = {
    "general": "일반",
    "vegetarian": "채식",
    "vegan": "비건",
    "halal": "할랄",
    "kosher": "코셔",
}

# 국적 선택 -> 주문 문장의 "뜻" 설명에 사용할 언어.
NATIONALITY_LANGUAGES: dict[str, str] = {
    "대한민국": "Korean",
    "미국": "English",
    "일본": "Japanese",
    "중국": "Chinese",
    "베트남": "Vietnamese",
    "태국": "Thai",
    "필리핀": "Filipino",
    "인도": "Hindi",
    "프랑스": "French",
    "독일": "German",
    "스페인": "Spanish",
}


def expand_allergy_labels(selected_labels: list[str]) -> list[str]:
    """사용자가 선택한 한글 알레르기 카테고리를 지식베이스 매칭용 영문 키워드로 확장한다."""
    keywords: list[str] = []
    for label in selected_labels:
        keywords.extend(ALLERGEN_CATEGORIES.get(label, [label]))
    return keywords


def create_default_profile() -> DietProfile:
    """빈 기본 프로필(알레르기 없음, 일반식, 중간 맵기)을 생성해 반환한다."""
    return DietProfile(
        allergies=[],
        custom_avoid_ingredients=[],
        diet_type="general",
        spice_sensitivity=3,
    )


def update_profile(
    profile: DietProfile,
    allergies: list[str] | None = None,
    custom_avoid_ingredients: list[str] | None = None,
    diet_type: str | None = None,
    spice_sensitivity: int | None = None,
) -> DietProfile:
    """전달된 필드만 갱신한 새 프로필을 반환한다."""
    return DietProfile(
        allergies=allergies if allergies is not None else profile.allergies,
        custom_avoid_ingredients=(
            custom_avoid_ingredients
            if custom_avoid_ingredients is not None
            else profile.custom_avoid_ingredients
        ),
        diet_type=diet_type if diet_type is not None else profile.diet_type,
        spice_sensitivity=(
            spice_sensitivity if spice_sensitivity is not None else profile.spice_sensitivity
        ),
    )


def save_profile_to_session(profile: DietProfile) -> None:
    """Streamlit session_state에 프로필을 저장한다."""
    st.session_state["diet_profile"] = profile


def load_profile_from_session() -> DietProfile:
    """Streamlit session_state에서 프로필을 불러온다. 없으면 기본 프로필 생성."""
    if "diet_profile" not in st.session_state:
        st.session_state["diet_profile"] = create_default_profile()
    return st.session_state["diet_profile"]
