# Results

This document records the evaluation run behind the **12/20 (60%)** headline
number, in enough detail to judge what that number is worth.

It contains only metadata, categories and aggregates. GAIA question text and
ground-truth answers are deliberately absent, and so are the agent's own answers
on the questions it got right — publishing those would leak the ground truth by
another route. The underlying files (`data/results.json`,
`data/gaia_validation.jsonl`) stay out of the repository for the same reason;
see [SETUP.md](SETUP.md) for how to obtain your own copy.

## Headline

| Metric | Value |
|---|---|
| Score | **12/20 (60%)** |
| Evaluation set | 20 questions, HuggingFace Agents Course evaluation set |
| GAIA difficulty | All 20 are Level 1 |
| Local harness vs. official grader | **Identical** — 12/20 both |
| Questions attempted | 20/20 |
| Unhandled exceptions | 0 |
| Empty answers | 0 |
| Questions with an attachment | 5 of 20 |
| Backend for the reported run | `qwen2.5-coder:32b` via local Ollama |

## The claim worth checking: the harness agreed with the official grader exactly

The local scoring harness (`scripts/run_local.py`) scored the run 12/20 against
GAIA's published answers. The course's official grader, given the same
submission, returned 12/20. Not close — the same number, on the same questions.

**What that means:** the measuring instrument is trustworthy. The normalization
layer in `src/answer.py` reproduces the grader's exact-match semantics closely
enough that a local run predicts the official result. Changes to the agent can
therefore be measured locally, immediately, and without spending submissions
from a limited quota.

**What that does not mean:** it says nothing about the agent being good. A
harness that agrees with the grader would agree just as exactly on a score of
4/20. The agreement validates the ruler, not the thing being measured. 60% on
twenty Level-1 questions is a modest result, and the section below on what this
number is not applies in full.

## Per-question breakdown

`task_id` is truncated to its first 8 characters. Failure categories are defined
in the next section.

> **This run predates the current normalizer.** The recorded answers are what
> the agent produced at the time, not what `src/answer.py` would produce from
> the same output today. The clearest case is `bda648d7`, whose stored `answer`
> is a fragment of the model's own reasoning beginning `"Thought: ..."`;
> `normalize()` at HEAD turns that same string into `"unknown"`. **The score is
> unaffected** — `"unknown"` is still wrong against the expected answer, so the
> question remains a miss and the total stays 12/20.

| task_id | Attachment | Correct | Failure category |
|---|---|---|---|
| `a1e91b78` | none | yes | -- |
| `2d83110e` | none | yes | -- |
| `4fc2f1ae` | none | yes | -- |
| `6f37996b` | none | yes | -- |
| `9d191bce` | none | yes | -- |
| `3cef3a44` | none | yes | -- |
| `305ac316` | none | yes | -- |
| `8e867cd7` | none | yes | -- |
| `cca530fc` | image (`.png`) | no | Tool |
| `cabe07ed` | none | no | Tool |
| `99c9cc74` | audio (`.mp3`) | no | Format |
| `f918266a` | script (`.py`) | yes | -- |
| `3f57289b` | none | yes | -- |
| `1f975693` | audio (`.mp3`) | no | Reasoning |
| `840bfca7` | none | no | Tool |
| `bda648d7` | none | no | Tool |
| `cf106601` | none | no | Reasoning |
| `a0c07678` | none | no | Reasoning |
| `7bd855d8` | spreadsheet (`.xlsx`) | yes | -- |
| `5a0c1adf` | none | yes | -- |

**A column is missing on purpose.** The run record does not log which tools were
called on which question — `scripts/run_local.py` persists the task id, level,
raw output, normalized answer, correctness, elapsed seconds and any exception,
and nothing else. Tool calls are printed to the console during a verbose run but
never written to disk. Rather than reconstruct that column by guessing from
attachment types, it is omitted. Adding a per-question tool trace to the result
record is the obvious fix and has not been done.

Attachment presence and type come from the GAIA record's `file_name` field, not
from the run output. Only the extension is reproduced here.

## Failure analysis

Eight misses, grouped by what would have to change to fix them.

| Category | Count |
|---|---|
| Tool | 4 |
| Reasoning | 3 |
| Format | 1 |
| Provider | 0 |

**Tool — 4.** The agent could not obtain the information the question depended
on, so no amount of reasoning could recover. Three are retrieval: multi-hop
research where the search-and-visit loop never reached the source document, and
one case where a target PDF was reached by URL but `visit_page` returned raw
bytes with no text-extraction path, leaving the agent looping over binary until
its step budget ran out. The fourth is vision: the image tool cannot transcribe
a chess position reliably enough to reason over it. These are capability gaps in
`src/tools.py`, not model failures.

**One of these misses became a test.** The PDF case above (`bda648d7`) is where
the regression case in `tests/test_answer.py` commented *"Observed: the agent
left its own reasoning as the answer"* comes from. The run surfaced a failure
mode nobody had anticipated — the agent emitting a `"Thought: ..."` fragment
where a final answer belonged, and the normalizer passing it through verbatim.
It is now pinned twice: once as a trimmed fixture, and once as the exact string
this run recorded, so that any future change to the prose rejection is measured
against what the agent actually emitted rather than a paraphrase. `normalize()`
collapses both to `"unknown"`. It is the one place in this document where a
specific observed failure is traceable to a specific test that keeps it from
returning silently.

**Reasoning — 3.** The agent retrieved the right source and drew the wrong
conclusion from it. The characteristic shape is partially correct: the right
kind of answer, scoped or selected wrongly — an over-inclusive list where a
narrower one was asked for, one of two requested items right and the other
wrong, a lookup landing on the wrong row. These are the failures a stronger
reasoning model would most plausibly fix.

**Format — 1.** The content was right and the string was not. Exact match gives
no credit for a list whose items are correct but ordered differently, or for a
term that drops a required modifier. `src/answer.py` normalizes case,
whitespace, articles and numeric formatting, but it cannot recover an ordering
convention the model never applied. One question was lost this way — a 5-point
swing on this set for a purely presentational miss.

**Provider — 0.** No question failed because a backend errored out. All 20
recorded `error: null`, and there were no empty answers. This category is listed
because provider failures are what the project is mostly about, and on this
particular run the retry and rotation layer absorbed everything without losing a
question. That is a result about the provider layer, on a sample of one run.

## What this number is not

**It is not a measurement with a usable margin of error.** Twenty questions. One
question is worth 5 percentage points. A 95% confidence interval around 12/20
runs roughly **39%–78%** (Wilson) — wide enough that this run and a run scoring
9/20 or 15/20 are not meaningfully distinguishable. Any comparison between two
versions of this agent that turns on one or two questions is noise. Treat 60% as
"somewhere in the middle", not as a figure with two significant digits.

**It is not a general capability score.** All 20 questions are GAIA Level 1, the
easiest tier. Levels 2 and 3 involve longer tool chains and were not attempted.
Nothing here predicts performance on them.

**It is exact-match scoring on a public benchmark.** Grading is string equality
after normalization: a correct answer phrased differently scores zero, and a
guess that happens to match scores one. GAIA's validation set is also public and
old enough to sit plausibly inside the training data of any current model, so
some fraction of correct answers may be recall rather than tool use. This run
does not separate the two.

**It measures accuracy only.** Wall-clock seconds per question are recorded in
the run output, but they are not a latency benchmark: the run spans a local
model, retries, backoff waits on rate limits and rotation between backends, so
the numbers reflect the state of five providers on one afternoon more than the
agent's speed. Token cost was not measured at all — no token counts, no spend,
no per-question cost. Any claim that this agent is fast or cheap is unsupported
by this run.

**It is one run.** Nothing here is averaged over repeated trials, and the agent
is not deterministic. Re-running would produce a different set of misses and
plausibly a different score inside the interval above.

## Reproducing this

```bash
python scripts/run_local.py --backend ollama
```

Requires GAIA's validation file, which is not distributed here. Without it the
agent still runs and answers; it just stops scoring. See [SETUP.md](SETUP.md).
