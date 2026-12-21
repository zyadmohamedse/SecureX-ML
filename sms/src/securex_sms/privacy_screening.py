"""Local pattern flags only. No network, auto-redaction or privacy-clearance claim."""

import re


PATTERNS = {
    "email_like": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    "phone_or_account_digits": re.compile(r"(?<!\w)\+?\d[\d ()-]{6,}\d(?!\w)"),
    "otp_context": re.compile(r"\b(?:otp|verification|passcode|password|code)\b|رمز|كود|كلمة\s*المرور", re.I),
    "url_query_or_fragment": re.compile(r"(?:https?://|www\.)[^\s]*[?#][^\s]+", re.I),
    "bidi_control": re.compile(r"[\u202a-\u202e\u2066-\u2069]"),
}


def privacy_flags(text: str) -> list[str]:
    return [name for name, pattern in PATTERNS.items() if pattern.search(text)]
