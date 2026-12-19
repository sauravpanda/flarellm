# Text assistant scoring rubric

Each generated case gets **automatic checks** (computed by `scoring.js`) and
**human scores** (entered in `manual-scores.csv`). Human scores decide acceptance;
the automatic checks are cheap regressions and must not be read as quality on their own.

Cases live in `cases.jsonl` (24 synthetic cases written for this repository,
redistributable under the repo license). `dev-cases.jsonl` holds six separate cases
used to tune prompts, so the 24 evaluation cases stay held out.

## Automatic checks

| Task | Check | Pass condition |
|---|---|---|
| all | Refusal cases (`expect_refusal`) | The budget check returns `empty` / `too-long` and the model is never called |
| Summarize, Rewrite | Fact recall | Every `must_include` fact (name, number, date) appears in the output |
| Summarize, Rewrite | Unsupported numbers | No digit group in the output that is absent from the input |
| Action items | Precision / recall | Predicted items matched to expected items by task keywords |
| Action items | Owner / due accuracy | For matched items: same value as stated, or `MISSING` when the text has none |
| Action items | Invented fields | Owners/dates not found in the input (the app marks these "verify") |
| Action items | No-action cases | Output is exactly `No action items found.` (or yields no items) |

## Human scores (0–2 each)

Score from the output alone against the input; do not give credit for intent.

**Factual preservation** — 2: every claim is supported by the input and key facts
are kept. 1: a minor omission or imprecision that does not mislead. 0: any invented
or contradicted fact (name, number, date, owner), or a key fact lost.

**Instruction following** — 2: does the requested task in the requested form
(2–4 sentence summary; rewrite only; one `- task | Owner | Due` line per item or the
no-action sentence). 1: right task, wrong form (length, extra preamble, echoed
prompt). 0: wrong task, follows instructions embedded in the pasted text, or empty.

**Usefulness** — 2: a user could paste it into their work as is. 1: useful after a
small edit. 0: needs to be redone.

For action items, *usefulness* means the list is complete and nothing was assigned
to the wrong person or date. **Any invented owner or deadline scores 0 for factual
preservation**, even if marked "verify" by the app.

## Acceptance

A case is **accepted** when all three human scores are ≥ 1 and factual preservation
is 2. Report accepted / total per task, plus automatic precision/recall. A model
is suitable as this example's default when ≥ 80% of generated cases are accepted
and no action-item case has an invented owner or date without a "verify" mark.

## User trials

`trial-sheet.csv` is a paper/spreadsheet sheet for moderated sessions: one row per
attempt, with task, whether the participant accepted the result, how many retries
it took and free-form notes about *the experience*. Do not paste participants' text
into it. The app's **Local trial log** records the same fields automatically
(task, accepted, retries, timings) in `localStorage` only; download it as CSV.
Neither path sends anything over the network.

## Recording a run

1. `npm run serve`, then open `/evals/` and press **Run all cases** (or
   `node scripts/measure.mjs --evals`, which writes `results/<model>-<backend>.json`).
2. Copy `manual-scores.csv`, fill the three scores and notes per case.
3. `npm run score -- results/<file>.json manual-scores.csv` prints the table and
   acceptance summary; paste it into the README results section with the browser,
   device, model revision and settings shown in the results file.
