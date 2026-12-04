"""Answer questions over filings with citations to the exact paragraphs.

With the `llm` extra and credentials, Claude answers from the retrieved paragraphs passed as
citable documents, so every claim points at a specific filing paragraph. Without them, an
extractive answer lists the top paragraphs with the same citation format.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

SYSTEM = ("You answer questions about changes in SEC filings using only the documents provided. "
          "Each document is one paragraph that changed year over year. Cite the paragraphs that "
          "support each statement. If the documents do not answer the question, say so.")


def _title(row: pd.Series) -> str:
    return (f"{row.get('ticker', '?')} {row.get('form', '10-K')} FY{row.get('fiscal_year', '?')} "
            f"Item {row.get('section', '?')} ({row.get('label', '?')}, accession {row.get('accession', '?')})")


@dataclass
class Answer:
    text: str
    citations: list[dict]
    mode: str


def extractive_answer(question: str, hits: pd.DataFrame) -> Answer:
    if hits.empty:
        return Answer("No matching changed paragraphs found.", [], "extractive")
    lines = [f"Top changed paragraphs for: {question}"]
    cites = []
    for i, (_, r) in enumerate(hits.iterrows(), 1):
        lines.append(f"[{i}] {_title(r)}: {r['text'][:240]}")
        cites.append({"n": i, "accession": r["accession"], "text_hash": r["text_hash"], "title": _title(r)})
    return Answer("\n".join(lines), cites, "extractive")


def claude_answer(question: str, hits: pd.DataFrame, model: str = "claude-opus-5-5") -> Answer:
    import anthropic

    client = anthropic.Anthropic()
    docs = [{"type": "document",
             "source": {"type": "text", "media_type": "text/plain", "data": r["text"]},
             "title": _title(r), "citations": {"enabled": True}} for _, r in hits.iterrows()]
    messages: Any = [{"role": "user", "content": [*docs, {"type": "text", "text": question}]}]
    with client.beta.messages.stream(
        model=model, max_tokens=4096, system=SYSTEM, messages=messages,
        # on a safety-classifier decline the API reruns the request on a fallback model
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        return extractive_answer(question, hits)
    parts, cites = [], []
    rows = hits.reset_index(drop=True)
    for block in msg.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for c in getattr(block, "citations", None) or []:
            r = rows.iloc[c.document_index]
            cites.append({"accession": r["accession"], "text_hash": r["text_hash"],
                          "title": c.document_title, "cited_text": c.cited_text})
    return Answer("".join(parts), cites, "llm")


def answer(question: str, hits: pd.DataFrame, use_llm: bool, model: str) -> Answer:
    if use_llm and not hits.empty:
        try:
            return claude_answer(question, hits, model)
        except Exception as exc:  # missing extra, credentials, or API error: degrade, don't fail
            log.warning("LLM answer unavailable (%s); returning extractive answer", exc)
    return extractive_answer(question, hits)
