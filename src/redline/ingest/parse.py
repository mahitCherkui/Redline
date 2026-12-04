"""HTML / iXBRL filing -> clean text -> sections (Item 1A, 3, 7 and 10-Q equivalents) -> paragraphs."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from redline.text import normalize, para_hash

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Section key -> heading regex. 10-Q: Part II Item 1A (risk factors), Part II Item 1 (legal),
# Part I Item 2 (MD&A) map onto the same keys so diffs line up across form types.
SECTION_PATTERNS_10K: dict[str, re.Pattern[str]] = {
    "1A": re.compile(r"^item\s*1a\.?\s*[\-–—:]?\s*risk\s+factors", re.I),
    "3": re.compile(r"^item\s*3\.?\s*[\-–—:]?\s*legal\s+proceedings", re.I),
    "7": re.compile(r"^item\s*7\.?\s*[\-–—:]?\s*management'?s?\s+discussion", re.I),
}
SECTION_PATTERNS_10Q: dict[str, re.Pattern[str]] = {
    "1A": re.compile(r"^item\s*1a\.?\s*[\-–—:]?\s*risk\s+factors", re.I),
    "3": re.compile(r"^item\s*1\.?\s*[\-–—:]?\s*legal\s+proceedings", re.I),
    "7": re.compile(r"^item\s*2\.?\s*[\-–—:]?\s*management'?s?\s+discussion", re.I),
}
ANY_ITEM = re.compile(r"^item\s*\d+[a-c]?\.?\s", re.I)
MIN_PARAGRAPH_CHARS = 40


@dataclass(frozen=True)
class Paragraph:
    section: str
    position: int
    text: str
    text_hash: str


def html_to_blocks(html: str) -> list[str]:
    """Block-level text in document order; tables (ToC, financials) are dropped."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "table", "ix:header"]):
        tag.decompose()
    blocks: list[str] = []
    for el in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "font", "span"]):
        if el.find(["p", "div", "li"]):  # only leaf-ish blocks
            continue
        text = normalize(el.get_text(" "))
        if text and (not blocks or blocks[-1] != text):
            blocks.append(text)
    return blocks


def extract_sections(blocks: list[str], form: str = "10-K") -> dict[str, list[str]]:
    """Split blocks by item headings. Takes the *last* matching heading per section so a
    table of contents that survived table stripping does not win over the body."""
    patterns = SECTION_PATTERNS_10Q if form.upper().startswith("10-Q") else SECTION_PATTERNS_10K
    starts: dict[str, int] = {}
    for i, b in enumerate(blocks):
        if len(b) > 200:
            continue
        for key, pat in patterns.items():
            if pat.match(b):
                starts[key] = i
    out: dict[str, list[str]] = {}
    for key, i in starts.items():
        body = []
        for b in blocks[i + 1:]:
            if len(b) < 200 and ANY_ITEM.match(b):
                break
            body.append(b)
        out[key] = body
    return out


def paragraphs(sections: dict[str, list[str]]) -> list[Paragraph]:
    out = []
    for key, blocks in sections.items():
        pos = 0
        for b in blocks:
            if len(b) < MIN_PARAGRAPH_CHARS:
                continue
            out.append(Paragraph(key, pos, b, para_hash(b)))
            pos += 1
    return out


def parse_filing(html: str, form: str = "10-K") -> list[Paragraph]:
    return paragraphs(extract_sections(html_to_blocks(html), form))
