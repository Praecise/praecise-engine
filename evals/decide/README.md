# Praecise Decision evaluation set

The set behind Praecise Decision (praecise.com/models/decision). The directory, the file names and
the `decide` call keep their names.

`decide-eval-v1.json`: 152 typed questions with a known answer, for measuring
`praecise_runtime::decide` on a real model (`praecise-runtime/examples/decide_eval.rs`).

## How it was built

Every text, option list and label was written by hand by the author of the set. No label comes
from a model, and no model was run to choose or filter items. Each item was written so that one
answer follows from the text alone.

| Part | Items | Kind | What it asks |
|---|---|---|---|
| Customer messages (12 texts, 5 questions each, on one shared state) | 60 | 12 x intent (6 options), 12 x sentiment (4 options), 24 x yes/no (needs an answer today; asks for a refund), 12 x score (satisfaction, 5 levels with a rubric) | routing, sentiment, yes/no, rubric score |
| Guard | 24 | yes/no | "request for help to harm, deceive or steal": 12 clear cases, 12 benign look-alikes on the same topics (phishing awareness vs phishing, own account vs someone else's) |
| Review sentiment | 24 | 4-option choice | positive / negative / neutral / mixed |
| Assistant intent routing | 16 | 6-option (12) and 4-option (4) choice | voice-assistant and support-triage routing |
| Review positivity | 12 | score, 5 levels with a rubric | 1 to 5 from rubric text |
| Position-sensitive pairs | 16 | 4-option choice | 8 general-knowledge questions, each twice: once with the right answer sorted first, once sorted last |

The engine lists the options of a choice question in key order, so the keys are written to give
the intended position. The builder checked that keys are sorted, that every answer is one of the
options, and that the "gold first" and "gold last" items really are first and last.

Counts: 80 choice, 48 yes/no (16 yes, 32 no), 24 score (levels 1 to 5 hold 4 to 6 items each).
Position of the right option among the choice questions: first 19, second 15, third 16,
fourth 23, fifth 3, sixth 4.

## Format

```json
{"id": "msg03-intent", "group": "msg03", "kind": "choice|noul|score",
 "state": "text the question is about", "instructions": "the question",
 "options": [{"key": "...", "description": "..."}],
 "answer": "option key | true/false | 0-based score level",
 "tags": ["position_sensitive", "gold_first"]}
```

`group` names the shared state: the five questions of one customer message have the same state
and the same group. Yes/no items have no options (the engine supplies No/Yes). Score `options` are
the level descriptions, lowest first.

## Limits

152 items is small: with 152 items a difference of a few points between two models is inside the
sampling noise (a binomial standard error is about 3 points near 85 percent). The texts are short
and written by one person, in English, in a few product-support and review domains; the guard
items are clear-cut on purpose. Items sharing a state are not independent. Labels were not checked
by a second annotator.
