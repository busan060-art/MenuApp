"""요리-재료-알레르겐 지식베이스 구축/로드 (PRD 6.2, 6.3)."""

import json
import os

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from models import DishInfo

_EMBEDDING_MODEL = "text-embedding-3-small"


def load_raw_dish_documents(data_path: str) -> list[DishInfo]:
    """data/ 폴더의 JSON 원본 데이터를 읽어 DishInfo 리스트로 변환한다."""
    with open(data_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    dishes: list[DishInfo] = []
    for item in raw_items:
        dishes.append(
            DishInfo(
                dish_name=item["dish_name"],
                aliases=item.get("aliases", []),
                region=item.get("region"),
                base_ingredients=item.get("base_ingredients", []),
                common_variants=item.get("common_variants", []),
                allergens=item.get("allergens", []),
                diet_flags=item.get("diet_flags", {}),
                spice_level=item.get("spice_level"),
                cooking_method=item.get("cooking_method"),
                source=item.get("source", "curated_db"),
            )
        )
    return dishes


def dish_info_to_document_text(dish: DishInfo) -> str:
    """DishInfo를 임베딩 대상 텍스트로 직렬화한다.

    검색 시 사용자는 메뉴명(+ 가격)만으로 질의하므로, 재료/알레르겐 등 상세 설명을
    길게 넣으면 임베딩 유사도가 오히려 희석되어 정확한 이름 매칭도 놓칠 수 있다.
    그래서 요리명/별칭/지역 등 식별 정보만 간결하게 임베딩하고, 상세 정보는
    metadata에 저장해 검색 이후에 그대로 꺼내 쓴다.
    """
    parts = [dish.dish_name]
    if dish.aliases:
        parts.append(", ".join(dish.aliases))
    if dish.region:
        parts.append(dish.region)
    return " | ".join(parts)


def _dish_info_to_metadata(dish: DishInfo) -> dict:
    """DishInfo를 FAISS 문서 metadata(dict)로 변환한다."""
    return {
        "dish_name": dish.dish_name,
        "aliases": dish.aliases,
        "region": dish.region,
        "base_ingredients": dish.base_ingredients,
        "common_variants": dish.common_variants,
        "allergens": dish.allergens,
        "diet_flags": dish.diet_flags,
        "spice_level": dish.spice_level,
        "cooking_method": dish.cooking_method,
        "source": dish.source,
    }


def metadata_to_dish_info(metadata: dict) -> DishInfo:
    """FAISS 검색 결과의 metadata를 다시 DishInfo로 역직렬화한다."""
    return DishInfo(
        dish_name=metadata.get("dish_name", ""),
        aliases=metadata.get("aliases", []),
        region=metadata.get("region"),
        base_ingredients=metadata.get("base_ingredients", []),
        common_variants=metadata.get("common_variants", []),
        allergens=metadata.get("allergens", []),
        diet_flags=metadata.get("diet_flags", {}),
        spice_level=metadata.get("spice_level"),
        cooking_method=metadata.get("cooking_method"),
        source=metadata.get("source", "curated_db"),
    )


def build_vector_store(data_path: str, index_save_path: str) -> FAISS:
    """원본 데이터를 임베딩하여 FAISS 인덱스를 생성하고 로컬에 저장한다."""
    dishes = load_raw_dish_documents(data_path)
    texts = [dish_info_to_document_text(dish) for dish in dishes]
    metadatas = [_dish_info_to_metadata(dish) for dish in dishes]

    embeddings = OpenAIEmbeddings(model=_EMBEDDING_MODEL)
    vector_store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    vector_store.save_local(index_save_path)
    return vector_store


def load_vector_store(index_save_path: str) -> FAISS:
    """저장된 FAISS 인덱스를 로드해 반환한다."""
    embeddings = OpenAIEmbeddings(model=_EMBEDDING_MODEL)
    return FAISS.load_local(
        index_save_path, embeddings, allow_dangerous_deserialization=True
    )


def get_or_build_vector_store(data_path: str, index_save_path: str) -> FAISS:
    """인덱스가 로컬에 있으면 로드하고, 없으면 새로 구축한다."""
    if os.path.exists(index_save_path):
        return load_vector_store(index_save_path)
    return build_vector_store(data_path, index_save_path)
