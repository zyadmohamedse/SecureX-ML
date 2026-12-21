"""App compatibility checks, explicitly distinct from truth/label review."""

import unicodedata

from .schema import kotlin_whitespace


def utf16_units(text: str) -> int:
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def text_flags(text: str, malformed: bool, policy: dict) -> list[str]:
    result = []
    if malformed:
        result.append("malformed_record")
    if not text or all(kotlin_whitespace(c) for c in text):
        result.append("empty_text")
    if utf16_units(text) > policy["max_utf16_units"]:
        result.append("app_length_exceeded")
    if any(unicodedata.category(c) == "Cc" and ord(c) not in policy["allowed_controls"] for c in text):
        result.append("disallowed_control")
    if any(unicodedata.category(c) == "Cs" for c in text):
        result.append("unpaired_surrogate")
    if "\ufffd" in text:
        result.append("replacement_character")
    return result
