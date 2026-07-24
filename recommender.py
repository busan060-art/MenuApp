"""대안 메뉴 추천 및 커스터마이징 문구 제안 (PRD 5.5)."""

from models import AlternativeSuggestion, DietProfile, MenuItem, RiskAssessment
from risk_checker import check_allergen_match


def find_safe_alternatives_on_menu(
    risky_assessment: RiskAssessment,
    all_assessments: list[RiskAssessment],
) -> list[MenuItem]:
    """같은 메뉴판 내에서 위험도가 낮은(safe) 다른 메뉴 항목을 찾아 반환한다."""
    return [
        a.menu_item
        for a in all_assessments
        if a.level == "safe" and a.menu_item.dish_name != risky_assessment.menu_item.dish_name
    ]


def suggest_customization(risky_assessment: RiskAssessment, profile: DietProfile) -> str:
    """위험/주의 요인을 제거하기 위한 커스터마이징 요청 문구(한국어)를 생성한다.

    이 문구는 order_generator에서 현지어 주문 문장에 반영된다.
    """
    dish = risky_assessment.dish_info
    if dish is None:
        return "이 메뉴는 정보가 부족하니 점원에게 알레르기/식성을 직접 확인해주세요."

    offending = check_allergen_match(dish, profile)
    if offending:
        return f"{', '.join(sorted(set(offending)))} 빼주세요."

    if risky_assessment.reasons:
        return f"{risky_assessment.reasons[0]} - 점원에게 확인 후 주문해주세요."

    return "점원에게 알레르기/식성을 직접 확인해주세요."


def build_alternative_suggestion(
    risky_assessment: RiskAssessment,
    all_assessments: list[RiskAssessment],
    profile: DietProfile,
) -> AlternativeSuggestion:
    """대체 메뉴 또는 커스터마이징 제안을 하나로 합쳐 AlternativeSuggestion을 생성한다."""
    alternatives = find_safe_alternatives_on_menu(risky_assessment, all_assessments)
    customization = suggest_customization(risky_assessment, profile)

    return AlternativeSuggestion(
        original_item=risky_assessment.menu_item,
        alternative_dish_name=alternatives[0].dish_name if alternatives else None,
        customization_request=customization,
        reason="; ".join(risky_assessment.reasons) if risky_assessment.reasons else "",
    )
