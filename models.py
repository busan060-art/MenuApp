"""메뉴Talk 전 모듈에서 공유하는 데이터 구조 정의."""

from dataclasses import dataclass, field
from typing import Literal, Optional

RiskLevel = Literal["safe", "caution", "danger"]
DishSource = Literal["curated_db", "llm_inference"]


@dataclass
class DietProfile:
    """사용자의 알레르기/식성/맵기 프로필 (PRD 5.2)."""

    allergies: list[str] = field(default_factory=list)
    custom_avoid_ingredients: list[str] = field(default_factory=list)
    diet_type: Literal["general", "vegetarian", "vegan", "halal", "kosher"] = "general"
    spice_sensitivity: int = 3  # 0~5, 낮을수록 매운맛에 민감


@dataclass
class MenuItem:
    """Vision으로 추출한 메뉴판의 개별 항목 (PRD 5.1)."""

    dish_name: str
    price: Optional[str] = None
    category: Optional[str] = None


@dataclass
class DishInfo:
    """지식베이스 검색 결과로 얻는 요리 상세 정보 (PRD 6.3 스키마)."""

    dish_name: str
    aliases: list[str] = field(default_factory=list)
    region: Optional[str] = None
    base_ingredients: list[str] = field(default_factory=list)
    common_variants: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)
    diet_flags: dict[str, bool | str] = field(default_factory=dict)
    spice_level: Optional[int] = None
    cooking_method: Optional[str] = None
    source: DishSource = "curated_db"


@dataclass
class RiskAssessment:
    """메뉴 항목별 위험도 판정 결과 (PRD 5.4)."""

    menu_item: MenuItem
    dish_info: Optional[DishInfo]
    level: RiskLevel
    reasons: list[str] = field(default_factory=list)
    acknowledged: bool = False


@dataclass
class AlternativeSuggestion:
    """대안 메뉴 또는 커스터마이징 요청 제안 (PRD 5.5)."""

    original_item: MenuItem
    alternative_dish_name: Optional[str] = None
    customization_request: Optional[str] = None
    reason: str = ""


@dataclass
class OrderLineItem:
    """주문할 메뉴 한 개와 그에 대한 요청사항(알레르겐 제외 등)."""

    dish_name: str
    requests: list[str] = field(default_factory=list)


@dataclass
class OrderSentence:
    """생성된 현지어 주문 문장 (PRD 5.6, 2개 이상 메뉴 동시 주문 지원).

    meaning은 사용자가 선택한 국적의 언어로 된 문장 뜻, pronunciation은 영어(로마자)
    발음 표기다.
    """

    dish_names: list[str]
    target_language: str
    sentence: str
    requests: list[str] = field(default_factory=list)
    meaning: str = ""
    pronunciation: str = ""
