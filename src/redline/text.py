"""Small text helpers shared across stages."""

from __future__ import annotations

import hashlib
import re

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def normalize(text: str) -> str:
    return _WS.sub(" ", text.replace("\xa0", " ")).strip()


def para_hash(text: str) -> str:
    """Content hash used as the cache / dedup / leakage key for a paragraph."""
    return hashlib.sha1(normalize(text).lower().encode("utf-8")).hexdigest()


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
