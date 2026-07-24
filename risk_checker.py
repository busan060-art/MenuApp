"""프로필-요리 정보 대조를 통한 위험도 판정 (PRD 5.4).

핵심 원칙(recall 우선): 알레르겐/식성 매칭이 모호하거나 정보가 불충분한 경우
반드시 "caution"(주의) 이상으로 판정해야 한다. "safe"로 판정하려면 위험 요소가
없다는 근거가 명확해야 한다. 위험 누락(false negative)을 과잉 경고보다 훨씬
엄격하게 방지하는 것이 이 모듈의 최우선 목표다.
"""

from models import DietProfile, DishInfo, MenuItem, RiskAssessment

_VEGETARIAN_CONFLICT_KEYWORDS = [
    "meat", "pork", "beef", "chicken", "fish", "shrimp", "shellfish", "oyster", "lard",
]
_VEGAN_CONFLICT_KEYWORDS = _VEGETARIAN_CONFLICT_KEYWORDS + ["egg", "dairy", "milk", "honey"]
_HALAL_CONFLICT_KEYWORDS = ["pork", "lard", "alcohol", "wine", "beer"]
_KOSHER_CONFLICT_KEYWORDS = ["pork", "shellfish", "shrimp"]


def _normalize(text: str) -> str:
    return text.strip().lower()


def check_allergen_match(dish: DishInfo, profile: DietProfile) -> list[str]:
    """프로필의 알레르기 항목과 요리의 allergens/base_ingredients를 대조해 매칭된 항목을 반환한다."""
    watch_list = [_normalize(a) for a in (profile.allergies + profile.custom_avoid_ingredients) if a]
    if not watch_list:
        return []

    dish_terms = [
        _normalize(t)
        for t in (dish.allergens + dish.base_ingredients + dish.common_variants)
        if t
    ]

    matched: list[str] = []
    for watch_item in watch_list:
        for term in dish_terms:
            if watch_item in term or term in watch_item:
                matched.append(watch_item)
                break
    return matched


def check_diet_type_conflict(dish: DishInfo, profile: DietProfile) -> list[str]:
    """식성(채식/비건/할랄/코셔) 제약과 요리의 diet_flags/재료를 대조해 위반 사유를 반환한다."""
    reasons: list[str] = []
    diet_type = profile.diet_type
    if diet_type == "general":
        return reasons

    flags = dish.diet_flags or {}
    all_terms = [_normalize(t) for t in (dish.base_ingredients + dish.common_variants) if t]

    if diet_type in ("vegetarian", "vegan"):
        flag_value = flags.get(diet_type)
        if flag_value is False:
            reasons.append(f"{diet_type} 조건에 맞지 않는 요리로 표시됨(diet_flags.{diet_type}=false)")
        elif flag_value is None:
            reasons.append(f"{diet_type} 여부가 지식베이스에 명시되어 있지 않음 (정보 불충분)")

        # diet_flags 값(특히 True)을 맹신하지 않고 재료 목록을 항상 교차검증한다.
        # 큐레이션 오류나 LLM 추론의 자기모순(예: vegetarian=true인데 재료에 닭고기)을
        # 잡아내기 위함 — halal/kosher 체크와 동일한 원칙.
        conflict_keywords = _VEGAN_CONFLICT_KEYWORDS if diet_type == "vegan" else _VEGETARIAN_CONFLICT_KEYWORDS
        hit = sorted({kw for kw in conflict_keywords if any(kw in term for term in all_terms)})
        if hit:
            reasons.append(f"{diet_type} 저해 가능 재료 포함 의심: {', '.join(hit)}")

    elif diet_type == "halal":
        halal_flag = flags.get("halal")
        if halal_flag is False:
            reasons.append("할랄 부적합으로 표시됨")
        elif isinstance(halal_flag, str):
            reasons.append(f"할랄 여부 불확실: {halal_flag}")
        elif halal_flag is None:
            reasons.append("할랄 여부가 지식베이스에 명시되어 있지 않음 (정보 불충분)")

        hit = sorted({kw for kw in _HALAL_CONFLICT_KEYWORDS if any(kw in term for term in all_terms)})
        if hit:
            reasons.append(f"할랄 저해 가능 재료 포함 의심: {', '.join(hit)}")

    elif diet_type == "kosher":
        # 코셔는 돼지고기/갑각류 금지, 육류-유제품 혼합 금지 등 복합 규정이 있으나
        # 지식베이스에 코셔 플래그가 없으므로 최소 규칙만 우선 체크하고 나머지는 불충분으로 표시한다.
        hit = sorted({kw for kw in _KOSHER_CONFLICT_KEYWORDS if any(kw in term for term in all_terms)})
        if hit:
            reasons.append(f"코셔 저해 가능 재료 포함 의심: {', '.join(hit)}")
        reasons.append("코셔 적합성은 지식베이스 정보만으로 완전히 판단할 수 없음 (정보 불충분)")

    return reasons


def check_spice_conflict(dish: DishInfo, profile: DietProfile) -> list[str]:
    """맵기 민감도와 요리의 spice_level을 비교해 위험 사유를 반환한다."""
    if dish.spice_level is None:
        return ["맵기 정보 불충분"]

    if dish.spice_level > profile.spice_sensitivity:
        return [f"맵기 단계({dish.spice_level})가 사용자 허용 수준({profile.spice_sensitivity})을 초과함"]

    return []


def assess_risk(menu_item: MenuItem, dish: DishInfo | None, profile: DietProfile) -> RiskAssessment:
    """위 세 가지 체크를 종합해 최종 위험도(safe/caution/danger)를 판정한다.

    dish가 None이거나 확정된 위반이 없어도 정보가 불충분/추정치인 경우
    "safe"로 판정하지 않는다 (recall 우선 원칙).
    """
    if dish is None:
        return RiskAssessment(
            menu_item=menu_item,
            dish_info=None,
            level="caution",
            reasons=["요리 정보를 찾을 수 없어 위험 여부를 확인할 수 없음"],
        )

    allergen_matches = check_allergen_match(dish, profile)
    diet_reasons = check_diet_type_conflict(dish, profile)
    spice_reasons = check_spice_conflict(dish, profile)

    reasons: list[str] = []
    level = "safe"

    if allergen_matches:
        reasons.append(f"알레르기 유발 가능 재료 포함: {', '.join(sorted(set(allergen_matches)))}")
        level = "danger"

    confirmed_diet_violation = any(("표시됨" in r) or ("의심" in r) for r in diet_reasons)
    uncertain_diet = any(("불확실" in r) or ("불충분" in r) for r in diet_reasons)

    if confirmed_diet_violation:
        level = "danger"
    elif uncertain_diet and level == "safe":
        level = "caution"
    reasons.extend(diet_reasons)

    if spice_reasons:
        reasons.extend(spice_reasons)
        if level == "safe":
            level = "caution"

    if dish.source == "llm_inference" and level == "safe":
        level = "caution"
        reasons.append("지식베이스에 없는 요리로 LLM 추정 정보에 기반함 (신뢰도 낮음)")

    return RiskAssessment(
        menu_item=menu_item,
        dish_info=dish,
        level=level,
        reasons=reasons,
    )
