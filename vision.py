"""메뉴판 이미지 → 원어 메뉴명 리스트 추출 (PRD 5.1, 6.1 ①).

기존 프로토타입(`미니프로젝트 3.ipynb`)의 ChatOpenAI vision 프롬프트 방식을 그대로 사용한다.
"""

import base64

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from models import MenuItem

_VISION_MODEL = "gpt-5.6-luna"

_EXTRACTION_PROMPT = (
    "이 이미지는 해외 식당 메뉴판이야. "
    "메뉴판에 보이는 항목을 '원어 메뉴명 | 가격(있으면)' 형태로 "
    "한 줄씩 나열해줘. 다른 설명은 붙이지 마."
)


def encode_image(image_path: str) -> str:
    """이미지 파일을 base64 문자열로 인코딩해 반환한다."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_menu_items(image_path: str) -> list[MenuItem]:
    """메뉴판 이미지에서 '원어 메뉴명 | 가격(옵션)' 목록을 추출해 MenuItem 리스트로 반환한다.

    실패(저화질/인식 불가 등) 시 빈 리스트를 반환하거나 예외를 발생시킨다.
    """
    try:
        base64_image = encode_image(image_path)
        model = ChatOpenAI(model=_VISION_MODEL, temperature=0)

        message = HumanMessage(
            content=[
                {"type": "text", "text": _EXTRACTION_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                },
            ]
        )
        response = model.invoke([message])
    except Exception as exc:  # noqa: BLE001 - 파일 읽기 실패/API 키 누락/호출 실패를 모두 포함해
        # 사용자에게 통일된 실패 메시지로 알려야 함 (개별 예외 타입을 노출하지 않음)
        raise RuntimeError(f"메뉴판 인식에 실패했습니다: {exc}") from exc

    return parse_vision_response(response.content)


def parse_vision_response(raw_text: str) -> list[MenuItem]:
    """Vision 모델의 원본 텍스트 응답을 MenuItem 리스트로 파싱한다.

    '메뉴명 | 가격' 형식이 아닌 줄(빈 줄, 안내 문구 등)은 건너뛴다.
    """
    items: list[MenuItem] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue

        parts = [p.strip() for p in line.split("|")]
        dish_name = parts[0].strip("-•* ").strip()
        if not dish_name:
            continue

        price = parts[1] if len(parts) > 1 and parts[1] else None
        items.append(MenuItem(dish_name=dish_name, price=price))

    return items
