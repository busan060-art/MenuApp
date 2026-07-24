"""메뉴명으로 지식베이스 RAG 검색 + LLM 추론 폴백 (PRD 5.3, 6.1 ③, 6.3)."""

import json

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from knowledge_base import metadata_to_dish_info
from llm_utils import strip_code_fence
from models import DishInfo, MenuItem

_INFERENCE_MODEL = "gpt-5.6-luna"

# FAISS는 L2 거리를 반환하므로 값이 작을수록 유사하다.
# 샘플 데이터 3건으로 실측한 값: 정확/유사 철자 매칭은 0.6~0.85, 지식베이스에 없는
# 요리는 1.0 이상으로 나타나 0.9를 임계값으로 설정했다. 지식베이스가 커지면 재조정 필요.
_SIMILARITY_DISTANCE_THRESHOLD = 0.9

_INFERENCE_PROMPT_TEMPLATE = (
    "다음은 해외 식당 메뉴 항목이다: '{dish_name}'.\n"
    "이 요리의 일반적인 재료 구성을 JSON으로만 답하라. 다른 설명은 절대 붙이지 마라.\n"
    "형식:\n"
    "{{\n"
    '  "base_ingredients": ["..."],\n'
    '  "common_variants": ["..."],\n'
    '  "allergens": ["..."],\n'
    '  "diet_flags": {{"vegetarian": true or false, "vegan": true or false, "halal": "true, false, or 확인필요"}},\n'
    '  "spice_level": 0부터 5 사이 정수 또는 null,\n'
    '  "cooking_method": "..."\n'
    "}}\n"
    "확실하지 않은 값은 null 또는 빈 리스트로 두고 추측해서 채우지 마라."
)


def search_dish_info(menu_item: MenuItem, vector_store, top_k: int = 3) -> list[DishInfo]:
    """지식베이스에서 메뉴명과 유사한 요리 문서를 top_k개 검색해 반환한다.

    거리(threshold)를 넘는 낮은 유사도 결과는 제외한다.
    """
    if vector_store is None:
        return []

    results = vector_store.similarity_search_with_score(menu_item.dish_name, k=top_k)

    dishes = []
    for doc, score in results:
        if score > _SIMILARITY_DISTANCE_THRESHOLD:
            continue
        dishes.append(metadata_to_dish_info(doc.metadata))
    return dishes


def infer_dish_info_via_llm(menu_item: MenuItem) -> DishInfo:
    """지식베이스에 없는 메뉴에 대해 LLM 추론으로 DishInfo를 생성한다.

    반환되는 DishInfo.source는 항상 "llm_inference"이며, 파싱 실패 시에도
    빈 정보로라도 source="llm_inference"를 유지해 위험도 판정에서
    caution 이상으로 처리되도록 한다.
    """
    model = ChatOpenAI(model=_INFERENCE_MODEL, temperature=0)
    prompt = _INFERENCE_PROMPT_TEMPLATE.format(dish_name=menu_item.dish_name)

    try:
        response = model.invoke([HumanMessage(content=prompt)])
        parsed = json.loads(strip_code_fence(response.content))
    except Exception:  # noqa: BLE001 - 추론/파싱 실패 시 정보 없음으로 처리
        parsed = {}

    return DishInfo(
        dish_name=menu_item.dish_name,
        base_ingredients=parsed.get("base_ingredients", []),
        common_variants=parsed.get("common_variants", []),
        allergens=parsed.get("allergens", []),
        diet_flags=parsed.get("diet_flags", {}),
        spice_level=parsed.get("spice_level"),
        cooking_method=parsed.get("cooking_method"),
        source="llm_inference",
    )


def get_dish_info(menu_item: MenuItem, vector_store, top_k: int = 3) -> DishInfo:
    """지식베이스 검색을 우선 시도하고, 결과가 없으면 LLM 추론으로 폴백한다."""
    candidates = search_dish_info(menu_item, vector_store, top_k=top_k)
    if candidates:
        return candidates[0]
    return infer_dish_info_via_llm(menu_item)
