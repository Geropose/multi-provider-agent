# multi-provider-agent

A GAIA benchmark agent that keeps working when the LLM provider does not.

[![Open in Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-blue)](https://huggingface.co/spaces/G33R0/multi-provider-agent)
[![CI](https://github.com/Geropose/multi-provider-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Geropose/multi-provider-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-complete-brightgreen.svg)]()

## Overview

[GAIA](https://arxiv.org/abs/2311.12983) is a benchmark of questions that are
trivial for a human and hard for an assistant: they require searching the web,
reading a spreadsheet, listening to a voice memo, or running an attached script,
and they are graded by exact string match. One extra word scores zero.

This agent answers them with a single reasoning loop, six tools, and a
deterministic formatting layer. It scores **12/20 (60%)** on the evaluation set
used by the HuggingFace Agents Course.

The part worth reading is not the agent loop, which is conventional. It is the
provider layer. During development the LLM backend failed five distinct ways —
an account with no credit, an exhausted monthly quota, a retired model ID, a
model listed by the API but carrying no free allowance, and a per-minute token
limit smaller than a single agent request. Each needed a different response, and
telling them apart turned out to be the difference between a run that finishes
and a run that stalls. The agent now runs against five interchangeable backends
and classifies failures by what will actually fix them.

**This repository is a curated republication.** The code predates it: the
project was reorganized, renamed, documented and published here as a single
starting point, so the commit history begins at publication rather than at
development.

## Key features

- **Five interchangeable LLM backends** — local Ollama, Gemini, Groq, Anthropic
  and HuggingFace Inference — selected by one flag, with no change to tools,
  scoring or submission code.
- **Failure-aware retries.** Per-minute limits wait; daily quotas, outages and
  oversized requests rotate to another model immediately. Non-transient errors
  propagate instead of burning time.
- **Deterministic answer normalization** for exact-match grading, covered by 21
  regression cases that run without an API key.
- **Six tools** covering web search, page reading, tabular and document files,
  script execution, vision and audio transcription.
- **Local scoring harness** that measures the real score without spending
  submissions. Its result matched the official grader exactly.

## Architecture

```mermaid
flowchart TB
    subgraph entry [Entry points]
        RL[scripts/run_local.py<br/>measure, do not submit]
        APP[app.py<br/>Gradio UI, submits]
    end

    subgraph core [src/]
        API[gaia_api.py<br/>questions, attachments, submission]
        AG[agent.py<br/>prompt assembly, agent construction]
        PR[providers.py<br/>backend selection, retry, rotation]
        AN[answer.py<br/>deterministic normalization]
        TL[tools.py<br/>six capabilities]
    end

    LOOP[smolagents CodeAgent<br/>writes Python, executes it, observes]
    LLM[(LLM provider)]
    SCORE[Scoring API]

    RL --> API
    APP --> API
    API --> AG
    AG --> LOOP
    PR --> LOOP
    LOOP <--> TL
    LOOP <--> LLM
    LOOP --> AN
    AN --> RL
    AN --> APP
    APP --> SCORE
```

A question enters as text and leaves as a bare string ready for character-by-
character comparison. `gaia_api` fetches it and resolves any attachment;
`agent` assembles the prompt, inlining tabular data rather than passing a path;
the CodeAgent iterates, writing Python that calls tools; `providers` absorbs
provider failures underneath; `answer` strips the result down to the value.

Splitting it this way is not decoration. When a result is wrong, the question is
*which stage* broke — and the runner logs the raw output next to the normalized
one precisely so that a reasoning failure can be told apart from a formatting
failure. They are fixed in different files.

## Tech stack

| Technology | Used for | Why |
|---|---|---|
| [smolagents](https://github.com/huggingface/smolagents) | Agent loop (`CodeAgent`) | Third-party. The model writes Python that calls tools as functions, so filtering and arithmetic happen in the same step as the lookup |
| [LiteLLM](https://github.com/BerriAI/litellm) | Provider abstraction | Third-party. One call signature across Gemini, Groq, Anthropic and Ollama — what makes swapping backends a one-line change |
| Ollama | Local inference | Third-party. The only backend with no quota, no key and no rate limit; produced the reported score |
| pandas, openpyxl, pypdf, python-docx, python-pptx | File readers | Third-party. One library per format behind a single `read_file` interface |
| faster-whisper | Audio transcription | Third-party. Runs locally, so audio questions do not depend on a provider |
| ddgs, markdownify | Web search and page extraction | Third-party. No API key required |
| Gradio | Space UI | Third-party. Required by the course deployment target |
| `src/providers.py` | Backend selection, error classification, model rotation | **Original.** The core of this project |
| `src/answer.py` | Exact-match normalization | **Original.** Deterministic, tested |
| `src/tools.py` | Six tool implementations | **Original**, wrapping the third-party readers above |
| `src/agent.py`, `src/gaia_api.py` | Prompt assembly, scoring API client | **Original** |
| `scripts/` | Local scoring, submission, provider diagnostics | **Original** |

## Results

| Metric | Value |
|---|---|
| Score on the course evaluation set | **12/20 (60%)** — [per-question breakdown](docs/RESULTS.md) |
| Local score vs. official grader | **Identical** (12/20 both) |
| Questions attempted | 20/20, no unhandled exceptions, no empty answers |
| Model used for the reported run | `qwen2.5-coder:32b` via local Ollama |

The local harness predicting the official result exactly is the more useful
number: it means further changes can be measured without spending submissions.

Of the eight misses: one requires a chess engine, two require multi-hop
research, one ran out of steps looping over a PDF it could not extract text
from, and four were near-misses — a list with four extra numbers, one of two
surnames wrong, a list in the wrong order, and the wrong country code.

## Getting started

```bash
git clone <repository-url>
cd multi-provider-agent
pip install -r requirements.txt
```

The default backend is local and needs no API key:

```bash
ollama pull qwen2.5-coder:32b
ollama pull qwen2.5vl:7b            # vision, for image questions
python scripts/run_local.py --backend ollama
```

To use a hosted provider instead, set its key and pass the flag:

```bash
export GEMINI_API_KEY="..."
python scripts/run_local.py --backend gemini
```

Scoring requires GAIA's validation file, which is **not distributed here** — see
[docs/SETUP.md](docs/SETUP.md). Without it the agent still runs; it just stops
reporting a score.

Run the tests with `pip install -r requirements-dev.txt` and then `pytest`.
They need no API key and no network.

The answer normalizer and the benchmark results are live at
[huggingface.co/spaces/G33R0/multi-provider-agent](https://huggingface.co/spaces/G33R0/multi-provider-agent),
where they run without a key. The full evaluation there is restricted to the
Space owner, because it spends that Space's provider quota.

Full instructions: [docs/SETUP.md](docs/SETUP.md).
Design rationale and decision records: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Publishing it as a HuggingFace Space: [docs/DEPLOY.md](docs/DEPLOY.md).

## Project structure

```
.
├── app.py                    # Gradio entry point (HuggingFace Space)
├── src/
│   ├── providers.py          # Backend selection, error classification, rotation
│   ├── observability.py      # Optional tracing; off unless Langfuse is configured
│   ├── agent.py              # Prompt assembly and agent construction
│   ├── tools.py              # Six tools: web, files, code, vision, audio
│   ├── answer.py             # Exact-match normalization
│   └── gaia_api.py           # Scoring API client
├── tests/
│   ├── test_answer.py        # 21 normalization cases, each from a real failure
│   ├── test_providers.py     # Failure classification, backend dispatch, pool
│   └── test_imports.py       # Every name imported from src exists
├── scripts/
│   ├── run_local.py          # Run and score without submitting
│   ├── submit.py             # Submit stored answers
│   ├── list_models.py        # Which model IDs the provider accepts
│   ├── check_models.py       # Which of them work under real conditions
│   └── diagnose.py           # Why the active provider is failing
├── docs/
│   ├── ARCHITECTURE.md       # Design rationale and decision records
│   ├── RESULTS.md            # The benchmark run, question by question
│   ├── SETUP.md              # Running it locally
│   └── DEPLOY.md             # Publishing it as a HuggingFace Space
├── .github/workflows/ci.yml  # Lint and tests on every push
├── pyproject.toml            # Tool configuration; not a packaging manifest
├── requirements.txt          # Runtime, pinned
├── requirements-dev.txt      # Adds pytest and ruff
├── requirements-observability.txt  # Adds Langfuse tracing (optional)
└── data/                     # Git-ignored: benchmark fixtures and results
```

## License

MIT — see [LICENSE](LICENSE). The GAIA benchmark itself is not included and is
governed by its own terms.
