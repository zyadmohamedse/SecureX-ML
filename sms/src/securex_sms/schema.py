"""Stable record vocabulary and content-free identities."""

from dataclasses import dataclass, field
import hashlib
import json
import unicodedata


LABELS = {"legitimate", "spam", "smishing", "uncertain", "unknown"}
LANGUAGES = {"ar", "en", "mixed", "arabizi", "other", "unknown"}


class IntakeError(Exception):
    """A coded error safe to print. Never include message contents or source values."""


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def file_hash(path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def analytical_text(text: str) -> str:
    # Kotlin Char.isWhitespace: Unicode separator categories plus Java whitespace controls.
    start, end = 0, len(text)
    while start < end and kotlin_whitespace(text[start]):
        start += 1
    while end > start and kotlin_whitespace(text[end - 1]):
        end -= 1
    return unicodedata.normalize("NFC", text[start:end])


def kotlin_whitespace(char: str) -> bool:
    return unicodedata.category(char) in {"Zs", "Zl", "Zp"} or ord(char) in {*range(9, 14), *range(28, 32)}


@dataclass
class Observation:
    record_id: str
    source_id: str
    source_family: str
    source_row: int
    input_sha256: str
    text: str
    original_label: str
    source_label: str
    language_claim: str
    language_hint: str
    origin: str
    channel: str
    raw_sha256: str
    nfc_sha256: str
    template_sha256: str
    flags: list[str] = field(default_factory=list)
    pii_flags: list[str] = field(default_factory=list)
    parent_ref: str | None = None
    source_timestamp: str | None = None
    timestamp_semantics: str = "unknown"
    acquired_at_utc: str | None = None
    acquisition_date: str | None = None

    def json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=True, separators=(",", ":"))
