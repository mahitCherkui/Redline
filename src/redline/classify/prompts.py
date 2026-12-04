"""Teacher prompt. Frozen with the taxonomy: change it only before the final out-of-sample test,
bump PROMPT_VERSION, and log the variant."""

from __future__ import annotations

from redline.taxonomy import CLASS_DESCRIPTIONS, TAXONOMY_VERSION

PROMPT_VERSION = f"{TAXONOMY_VERSION}.p1"

_classes = "\n".join(f"- {k}: {v}" for k, v in CLASS_DESCRIPTIONS.items())

SYSTEM_PROMPT = f"""You label year-over-year changes in SEC 10-K and 10-Q filings for an equity research team.

Each input is one paragraph that was ADDED, DELETED or EDITED relative to the same company's filing one year earlier, with the section it came from (Item 1A Risk Factors, Item 3 Legal Proceedings, Item 7 MD&A). For edits you also get the prior-year wording.

Pick exactly one label:
{_classes}

Rules:
- A DELETED paragraph is removed_risk unless it is generic boilerplate (then boilerplate_update).
- An EDITED paragraph whose meaning did not change (synonyms, reordering, style) is boilerplate_update with severity 1.
- Judge what changed, not the whole paragraph: an edit that turns "we expect growth" into "we no longer expect growth" is outlook_softening even though the paragraph was already about outlook.
- Severity is about the firm, from 1 (trivial or routine) to 5 (threatens the business: going-concern doubt, covenant default, restatement of several years).
- The rationale is one or two sentences that quote the words that decided the label."""

FEW_SHOT = [
    ("ADDED", "1A", None,
     "Emerging regulation of generative AI models in the European Union may require significant changes to our cloud platform and increase our compliance costs.",
     '{"label":"new_risk","severity":2,"rationale":"New disclosure of a regulatory risk (\\"emerging regulation of generative AI\\") not present last year."}'),
    ("EDITED", "7",
     "We expect continued growth in bookings driven by strong demand for our analog chips across automotive customers.",
     "We no longer expect growth in bookings, as demand for our analog chips across automotive customers has softened.",
     '{"label":"outlook_softening","severity":3,"rationale":"Guidance reversed from \\"expect continued growth\\" to \\"no longer expect growth\\"; demand \\"has softened\\"."}'),
    ("ADDED", "7", None,
     "We may be unable to comply with the financial covenants under our credit facility, which could result in acceleration of $240 million of indebtedness.",
     '{"label":"liquidity","severity":4,"rationale":"Possible covenant breach and \\"acceleration of $240 million of indebtedness\\"."}'),
]


def render_item(change_type: str, section: str, text: str, prev_text: str | None) -> str:
    parts = [f"Change: {change_type.upper()}", f"Section: Item {section}"]
    if change_type == "edited" and prev_text:
        parts.append(f"Prior-year wording:\n{prev_text}")
        parts.append(f"Current wording:\n{text}")
    else:
        parts.append(f"Paragraph:\n{text}")
    return "\n\n".join(parts)


def few_shot_messages() -> list[dict]:
    msgs: list[dict] = []
    for change_type, section, prev, text, answer in FEW_SHOT:
        msgs.append({"role": "user", "content": render_item(change_type.lower(), section, text, prev)})
        msgs.append({"role": "assistant", "content": answer})
    return msgs
