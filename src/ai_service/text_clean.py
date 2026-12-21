"""Small text cleanup helpers shared by AI-backed publishers."""

from __future__ import annotations

import re

_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_UNDERLINE_BOLD = re.compile(r"__(.+?)__", re.S)
_INLINE_CODE = re.compile(r"`([^`]+)`")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
_EXTRA_STARS = re.compile(r"\*{2,}")


def clean_ai_text(text: str | None) -> str:
    """Remove markdown artefacts a model may leak into Uzbek copy.

    Telegram posts are sent with ``parse_mode=HTML`` and Telegraph pages are
    escaped, so literal ``**`` markers look broken. Keep the words, drop the
    formatting syntax.
    """
    if not text:
        return ""
    value = str(text)
    value = _BOLD.sub(r"\1", value)
    value = _UNDERLINE_BOLD.sub(r"\1", value)
    value = _INLINE_CODE.sub(r"\1", value)
    value = _HEADING.sub("", value)
    value = _EXTRA_STARS.sub("", value)
    value = value.replace("```", "")
    return value.strip()
