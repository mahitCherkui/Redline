# Labeling guidelines (taxonomy v1)

You are labeling one **changed paragraph** at a time: a paragraph that was added, deleted or edited compared with the same company's filing a year earlier. Label **what changed**, not what the paragraph is about.

Each row gets:
- `label`: exactly one of the eight classes below
- `severity`: 1–5
- `notes`: optional, but write one whenever you hesitated

Read the whole paragraph (and the prior wording for edits) before deciding. Don't look at model predictions while labeling.

## Classes

| Label | Use when the change… | Typical cues | Not this class when… |
|---|---|---|---|
| `new_risk` | discloses a risk that was not there last year | "may adversely affect", a new regulation, technology or market | it is about lawsuits (→ `litigation`), funding (→ `liquidity`), customers/suppliers (→ `concentration`) |
| `removed_risk` | drops a risk disclosure that was there last year | a deleted risk-factor paragraph | the deleted text was generic legal wording (→ `boilerplate_update`) |
| `litigation` | adds or expands lawsuits, investigations, subpoenas, enforcement | "class action", "SEC subpoena", "Department of Justice", "complaint filed" | the paragraph only restates an old case with a new date (→ `boilerplate_update`, severity 1) |
| `outlook_softening` | weakens guidance, demand or growth expectations, or adds hedging to forward-looking statements | "no longer expect", "softened", "uncertain", "may not achieve" | the weakness is about funding or solvency (→ `liquidity`) |
| `concentration` | increases dependence on a few customers or suppliers | "one customer accounted for 38%", "single-source supplier" | |
| `liquidity` | raises going-concern doubt, covenant pressure, or funding or cash shortfalls | "substantial doubt", "covenant", "acceleration", "additional financing" | it is only about the cost of borrowing in general (→ `new_risk`) |
| `accounting` | discloses restatements, material weaknesses, auditor changes or accounting-policy changes with economic content | "material weakness", "restatement", "dismissed our auditor" | it adopts a new standard that every filer adopts (→ `boilerplate_update`) |
| `boilerplate_update` | changes wording with no economic content | synonyms, reordering, dates, cross-references, standard legal phrasing | |

### Tie-breakers

1. Specific beats generic: `liquidity`, `litigation`, `accounting` and `concentration` win over `new_risk` and `outlook_softening`.
2. Of two specific classes, pick the one the paragraph would be filed under by an analyst reading it in a hurry. Note the other in `notes`.
3. Edits: if the meaning did not change, it is `boilerplate_update`, severity 1, however long the edit.

## Severity

| Severity | Meaning | Example |
|---|---|---|
| 1 | Trivial or routine | Updated a date; reworded an existing risk |
| 2 | Worth noting, unlikely to matter on its own | A new, generic regulatory risk |
| 3 | Material for a part of the business | Demand for one product line has softened |
| 4 | Material for the firm | Possible covenant breach; a DOJ investigation |
| 5 | Threatens the business | Going-concern doubt; restatement of several years |

## Process

1. `redline gold export --n 500` writes `eval/gold/to_label.csv`.
2. Fill in `label`, `severity` and `notes`. Keep the other columns unchanged.
3. Save as `eval/gold/labeled.csv` and run `redline gold import`. It validates the labels and freezes `eval/gold/gold.parquet`.
4. A second labeler (or you, at least a week later, without the first labels) labels a random 150 rows. Report Cohen's kappa on the label; under 0.6 means the guidelines need work before the model numbers mean anything.
5. Disagreements: discuss, update these guidelines with the rule you agreed on, and record the change at the bottom of this file. Do **not** relabel the frozen gold set to match a model.

## Changelog

- v1: initial guidelines, frozen with taxonomy v1 and prompt p1.
