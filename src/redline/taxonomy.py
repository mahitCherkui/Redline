"""The frozen change taxonomy (8 classes + severity). Freeze before the out-of-sample test."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TAXONOMY_VERSION = "v1"

CHANGE_CLASSES: tuple[str, ...] = (
    "new_risk",
    "removed_risk",
    "litigation",
    "outlook_softening",
    "concentration",
    "liquidity",
    "accounting",
    "boilerplate_update",
)

ChangeClass = Literal[
    "new_risk",
    "removed_risk",
    "litigation",
    "outlook_softening",
    "concentration",
    "liquidity",
    "accounting",
    "boilerplate_update",
]

CLASS_DESCRIPTIONS: dict[str, str] = {
    "new_risk": "A risk the firm did not disclose last year (new technology, regulation, market).",
    "removed_risk": "A risk disclosure that was dropped since last year.",
    "litigation": "New or expanded lawsuits, investigations, subpoenas, regulatory actions.",
    "outlook_softening": "Weaker guidance, demand, growth expectations; hedged forward language.",
    "concentration": "Dependence on a few customers or suppliers.",
    "liquidity": "Going concern doubt, covenant pressure, funding or cash shortfalls.",
    "accounting": "Restatements, material weaknesses, auditor or accounting-policy changes.",
    "boilerplate_update": "Generic legal or template wording changes with no economic content.",
}

# Prior sign/weight of each class for the hand-built composite score. These are a hypothesis
# written down before testing; the ML ranker learns its own weights from the features.
SIGNAL_WEIGHTS: dict[str, float] = {
    "new_risk": -1.0,
    "removed_risk": 0.5,
    "litigation": -1.0,
    "outlook_softening": -1.5,
    "concentration": -0.7,
    "liquidity": -2.0,
    "accounting": -1.2,
    "boilerplate_update": 0.0,
}


class ChangeLabel(BaseModel):
    """Structured output the teacher LLM must return for one changed paragraph."""

    label: ChangeClass
    severity: int = Field(ge=1, le=5, description="1 = trivial, 5 = existential for the firm")
    rationale: str = Field(description="One or two sentences citing the words that decided it")
