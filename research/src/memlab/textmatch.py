"""Text normalisation and surface-form matching shared by the simulator checks and the scorer."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    return _WS.sub(" ", text).strip()


def _pattern(form: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(normalize(form)) + r"(?![a-z0-9])")


_CACHE: dict[str, re.Pattern[str]] = {}


def contains_form(text: str, form: str) -> bool:
    pat = _CACHE.get(form)
    if pat is None:
        pat = _CACHE[form] = _pattern(form)
    return pat.search(normalize(text)) is not None


def contains_any(text: str, forms: list[str] | tuple[str, ...]) -> bool:
    return any(contains_form(text, f) for f in forms)


def matched_forms(text: str, forms: list[str] | tuple[str, ...]) -> list[str]:
    return [f for f in forms if contains_form(text, f)]
