"""Teacher labelers.

- `ClaudeTeacher`: a frontier LLM with schema-validated structured output (Pydantic
  `ChangeLabel`), few-shot prompt and a short rationale. Needs `pip install -e .[llm]` and
  credentials (`ant auth login`, or ANTHROPIC_API_KEY).
- `SimulatedTeacher`: for the synthetic universe only. Returns the planted label with a
  configurable error rate so the distillation, routing and evaluation code paths run in CI
  without an API key. It is a stand-in for a fallible LLM, not a model.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from redline.classify.baselines import KeywordClassifier
from redline.classify.prompts import PROMPT_VERSION, SYSTEM_PROMPT, few_shot_messages, render_item
from redline.taxonomy import CHANGE_CLASSES, ChangeLabel

log = logging.getLogger(__name__)

# Rough per-paragraph token use, for cost reporting (input includes the cached system prompt).
TEACHER_TOKENS_IN = 900
TEACHER_TOKENS_OUT = 120
# USD per million tokens (input, output). Update if you change REDLINE_TEACHER_MODEL.
MODEL_PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
                "claude-haiku-5-5": (0.10, 0.50)}


def teacher_cost_per_paragraph(model: str) -> float:
    pin, pout = MODEL_PRICES.get(model, (4.0, 20.0))
    return (TEACHER_TOKENS_IN * pin + TEACHER_TOKENS_OUT * pout) / 1e6


@dataclass
class ClaudeTeacher:
    model: str = "claude-opus-5-5"
    max_workers: int = 8

    @property
    def version(self) -> str:
        return f"{self.model}:{PROMPT_VERSION}"

    def __post_init__(self) -> None:
        import anthropic  # optional dependency

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()  # picks up `ant auth login` or ANTHROPIC_API_KEY
        self._shots = few_shot_messages()

    def _one(self, change_type: str, section: str, text: str, prev_text: str | None) -> ChangeLabel:
        messages: Any = [*self._shots,
                         {"role": "user", "content": render_item(change_type, section, text, prev_text)}]
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=1024,
            # Server-side fallback: if a safety classifier declines, the API reruns the request
            # on a fallback model in the same call instead of returning a refusal.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_format=ChangeLabel,
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            raise RuntimeError(f"teacher returned no label (stop_reason={resp.stop_reason})")
        return resp.parsed_output

    def label(self, items: pd.DataFrame) -> pd.DataFrame:
        """items: change_type, section, text, prev_text, text_hash."""

        def run(row) -> dict:
            try:
                out = self._one(row.change_type, row.section, row.text, row.prev_text)
                return {"text_hash": row.text_hash, "label": out.label, "severity": out.severity,
                        "confidence": 1.0, "rationale": out.rationale}
            except (self._anthropic.APIError, RuntimeError) as exc:
                log.warning("teacher failed on %s: %s", row.text_hash[:8], exc)
                return {"text_hash": row.text_hash, "label": None, "severity": None,
                        "confidence": 0.0, "rationale": str(exc)}

        with ThreadPoolExecutor(self.max_workers) as pool:
            rows = list(pool.map(run, items.itertuples(index=False)))
        return pd.DataFrame(rows).dropna(subset=["label"])


# Plausible confusions for the simulated teacher's mistakes.
_CONFUSABLE = {
    "new_risk": ["concentration", "boilerplate_update"],
    "removed_risk": ["boilerplate_update"],
    "litigation": ["new_risk"],
    "outlook_softening": ["liquidity", "new_risk"],
    "concentration": ["new_risk"],
    "liquidity": ["outlook_softening"],
    "accounting": ["litigation", "new_risk"],
    "boilerplate_update": ["new_risk", "removed_risk"],
}


@dataclass
class SimulatedTeacher:
    truth: pd.DataFrame          # text_hash, label, severity (synthetic ground truth)
    error_rate: float = 0.08
    seed: int = 11
    version: str = f"simulated-teacher:{PROMPT_VERSION}"

    def __post_init__(self) -> None:
        t = self.truth.dropna(subset=["label"]).drop_duplicates("text_hash")
        self._truth = t.set_index("text_hash")[["label", "severity"]]
        self._fallback = KeywordClassifier()

    def label(self, items: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        out = []
        for row in items.itertuples(index=False):
            if row.text_hash in self._truth.index:
                label = str(self._truth.at[row.text_hash, "label"])
                sev = int(self._truth.at[row.text_hash, "severity"])
            elif row.change_type == "edited":
                label, sev = "boilerplate_update", 1   # cosmetic edit that crossed the threshold
            else:
                label = self._fallback.predict_one(row.change_type, row.section, row.text)
                sev = 2
            if rng.random() < self.error_rate:
                label = str(rng.choice(_CONFUSABLE[label]))
            sev = int(np.clip(sev + rng.choice([-1, 0, 0, 0, 1]), 1, 5))
            out.append({"text_hash": row.text_hash, "label": label, "severity": sev,
                        "confidence": 1.0, "rationale": "simulated"})
        return pd.DataFrame(out)


def label_with_cache(teacher, items: pd.DataFrame, cache) -> pd.DataFrame:
    """Label only paragraphs not already cached under this teacher version."""
    items = items.drop_duplicates("text_hash")
    hit = cache.get_many(items["text_hash"].tolist(), teacher.version)
    todo = items[~items["text_hash"].isin(hit["text_hash"])]
    log.info("teacher %s: %d cached, %d to label", teacher.version, len(hit), len(todo))
    fresh = teacher.label(todo) if len(todo) else hit.iloc[0:0]
    if len(fresh):
        cache.put_many(fresh, teacher.version)
    return pd.concat([hit, fresh], ignore_index=True)


def classes() -> Iterable[str]:
    return CHANGE_CLASSES
