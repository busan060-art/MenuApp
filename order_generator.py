"""선택 메뉴(2개 이상 가능) + 요청사항 → 현지어 주문 문장 생성 (PRD 5.6).

주문 문장과 함께 사용자 언어로 된 뜻, 영어(로마자) 발음 표기를 함께 생성한다.
"""

import json

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from llm_utils import strip_code_fence
from models import OrderLineItem, OrderSentence

_ORDER_MODEL = "gpt-5.6-luna"

_PROMPT_TEMPLATE = (
    "너는 해외 식당에서 메뉴를 주문하는 여행자를 돕는 도우미야.\n"
    "아래 메뉴들을 {target_language}로 한 번에 자연스럽게 주문하는 문장 하나를 만들어줘.\n"
    "요청사항이 있으면 반드시 문장에 반영해줘.\n\n"
    "주문 항목:\n{items_block}\n\n"
    "다음 JSON 형식으로만 답해. 다른 설명은 절대 붙이지 마.\n"
    "{{\n"
    '  "sentence": "{target_language}로 된 자연스러운 주문 문장",\n'
    '  "meaning": "위 문장의 뜻을 {user_language}로 설명",\n'
    '  "pronunciation": "위 문장을 영어 알파벳으로 읽는 법(로마자 표기)"\n'
    "}}\n"
)


def _format_items_block(items: list[OrderLineItem]) -> str:
    lines = []
    for item in items:
        line = f"- {item.dish_name}"
        if item.requests:
            line += f" ({'; '.join(item.requests)})"
        lines.append(line)
    return "\n".join(lines)


def generate_order_sentence(
    items: list[OrderLineItem],
    target_language: str,
    user_language: str,
) -> OrderSentence:
    """메뉴 1개 이상을 하나의 현지어 주문 문장으로 합치고,
    사용자 언어로 된 뜻과 영어 발음 표기를 함께 생성한다.
    """
    if not items:
        raise ValueError("주문할 메뉴가 1개 이상 필요합니다.")

    model = ChatOpenAI(model=_ORDER_MODEL, temperature=0)
    prompt = _PROMPT_TEMPLATE.format(
        target_language=target_language,
        user_language=user_language,
        items_block=_format_items_block(items),
    )

    response = model.invoke([HumanMessage(content=prompt)])
    try:
        parsed = json.loads(strip_code_fence(response.content))
    except (json.JSONDecodeError, TypeError):
        # 파싱 실패 시에도 문장 자체는 그대로 보여주고, 뜻/발음만 비워둔다.
        parsed = {"sentence": response.content.strip(), "meaning": "", "pronunciation": ""}

    return OrderSentence(
        dish_names=[item.dish_name for item in items],
        target_language=target_language,
        sentence=parsed.get("sentence", "").strip(),
        requests=[r for item in items for r in item.requests],
        meaning=parsed.get("meaning", "").strip(),
        pronunciation=parsed.get("pronunciation", "").strip(),
    )


def format_for_display(order: OrderSentence) -> str:
    """생성된 주문 문장을 점원에게 보여줄 화면용 문자열로 포맷한다."""
    header = ", ".join(order.dish_names)
    lines = [header, "", order.sentence]
    if order.meaning:
        lines += ["", f"뜻: {order.meaning}"]
    if order.pronunciation:
        lines += ["", f"발음: {order.pronunciation}"]
    return "\n".join(lines)
