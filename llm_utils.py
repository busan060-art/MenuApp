"""LLM 응답 후처리 공용 유틸리티."""

import re

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def strip_code_fence(text: str) -> str:
    """모델이 지시를 어기고 ```json ... ``` 로 감싸 응답하는 경우를 대비해 벗겨낸다."""
    return _CODE_FENCE_RE.sub("", text.strip()).strip()
