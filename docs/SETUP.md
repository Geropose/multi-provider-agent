# Setup

## Prerequisites

- Python 3.12 (developed and tested on 3.12.9)
- [Ollama](https://ollama.com/) for the default local backend, or an API key
  for one of the hosted providers
- Roughly 20 GB of disk space if using the local 32B model

## Installation

```bash
git clone <repository-url>
cd multi-provider-agent
pip install -r requirements.txt
```

## Choosing a backend

The backend is selected per run with `--backend`, or globally with the
`MODEL_BACKEND` environment variable. The flag wins.

| Backend | Key required | Notes |
|---|---|---|
| `ollama` | none | Default. No quota, no rate limit. Produced the reported 60% |
| `gemini` | `GEMINI_API_KEY` | Free tier: 20 requests per model per day. Use Flash models — Pro models report `limit: 0` on the free tier |
| `groq` | `GROQ_API_KEY` | Free tier cannot run this agent: 8,000 tokens/minute against ~11,500 per request. A paid tier lifts this |
| `anthropic` | `ANTHROPIC_API_KEY` | Paid, no practical ceiling |
| `hf` | `HF_TOKEN` | Free monthly credit, exhausted by roughly one run |

`--backend` is preferred over the environment variable because environment
variables do not survive closing a terminal — a new window silently falls back
to the default and the run fails asking for another vendor's key.

### Local (default)

```bash
ollama pull qwen2.5-coder:32b     # main model, ~20 GB
ollama pull qwen2.5vl:7b          # vision, for image questions, ~6 GB
python scripts/run_local.py --backend ollama
```

The 32B model does not fit entirely in 16 GB of VRAM; Ollama offloads the
remainder to system RAM. Expect roughly two minutes per question. For speed at
the cost of accuracy, `qwen2.5-coder:14b` runs fully on GPU:

```bash
export OLLAMA_MODEL_ID="ollama_chat/qwen2.5-coder:14b"
```

### Hosted provider

```bash
export GEMINI_API_KEY="..."           # bash
$env:GEMINI_API_KEY = "..."           # PowerShell

python scripts/run_local.py --backend gemini
```

Copy `.env.example` to `.env` as a reference for the available variables. The
file is git-ignored and is not read automatically — export the variables in
your shell, or load them with your own tooling.

## Benchmark data

**The GAIA dataset is not distributed with this repository.** GAIA is a gated
dataset whose validation split ships with reference answers; redistributing it
would let anyone score without solving anything.

Two files are expected, both git-ignored:

| Path | Contents | Needed for |
|---|---|---|
| `data/gaia_validation.jsonl` | Validation split with reference answers | Local scoring only |
| `data/attachments/` | Files referenced by questions | Any question with an attachment |

To obtain them, request access to
[`gaia-benchmark/GAIA`](https://huggingface.co/datasets/gaia-benchmark/GAIA) on
HuggingFace and accept its terms.

Both are optional in different ways:

- Without `gaia_validation.jsonl`, the agent still answers every question; the
  runner simply stops reporting a score.
- Without `data/attachments/`, the five questions carrying attachments will
  fail. The scoring API's `/files/{task_id}` endpoint currently returns 404,
  which is why the local copy is the working path.

Point elsewhere if your copy lives somewhere else:

```bash
export GAIA_LOCAL_FILES="/path/to/attachments"
```

## Running

```bash
# Full run, scored locally, nothing submitted
python scripts/run_local.py --backend ollama

# Only questions not yet answered correctly (saves quota on hosted backends)
python scripts/run_local.py --backend ollama --pending

# One question, with full step-by-step output
python scripts/run_local.py --task 8e867cd7-cff9-4e6c-867a-ff5ddc2550be

# First three questions, quiet
python scripts/run_local.py --limit 3 --quiet
```

Results are written to `data/results.json` **after every question**, so an
interrupted run loses nothing and `--pending` resumes from it.

## Submitting

Submission is separate from running: answers are already stored, and a failed
POST should not require recomputing them.

```bash
# Dry run: prints exactly what would be sent
python scripts/submit.py --user YOUR_HF_USERNAME --space https://huggingface.co/spaces/YOUR_USER/YOUR_SPACE/tree/main

# Send it
python scripts/submit.py --user YOUR_HF_USERNAME --space https://huggingface.co/spaces/YOUR_USER/YOUR_SPACE/tree/main --confirm
```

The submission POST can originate from any machine; the Space only needs to
exist and be public so the code is inspectable.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

No API key and no network. They cover the deterministic layers: 21 regression
cases over the answer normalizer; provider failure classification — whether an
error means wait, rotate, or propagate; backend selection; and a static check
that every name imported from `src` exists, scripts included. Each normalizer
case corresponds to a real failure mode observed during development.

The agent loop and the tools are not covered, because both need a live model or
live network. See the limitations section of
[ARCHITECTURE.md](ARCHITECTURE.md).

## Tracing (optional)

A run reports a score. It does not, on its own, report what a question cost, how
long a step took, or how often each class of provider failure fired. Langfuse
answers those, and it is off unless you configure it.

```bash
pip install -r requirements-observability.txt
```

Then set three variables. `.env` in the repository root is read by every entry
point — it is git-ignored, and values already exported in your shell win over it:

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

Keys come from your Langfuse project under *Settings → API Keys*. **Check the
host.** Langfuse's US and EU clouds are separate deployments on different
domains, and keys from one are rejected by the other — the failure looks like
bad credentials rather than a wrong address. Copy the host from *Settings →
General*. `LANGFUSE_BASE_URL` is accepted as an alias, because that is the name
Langfuse's own setup snippet uses.

`run_local.py` prints what it decided on the line above the run:

```
Tracing: tracing on -> https://us.cloud.langfuse.com
Tracing: tracing off (LANGFUSE_SECRET_KEY not set)
Tracing: tracing off (credentials rejected by https://cloud.langfuse.com -- ...)
```

Without the keys, or without the packages, the agent behaves exactly as it does
otherwise: no imports are attempted and no network call is made. Tracing is a
lens on the run, so it is never allowed to fail one — every path through
`src/observability.py` degrades to a printed line.

Instrumentation is not hand-written. `openinference-instrumentation-smolagents`
patches smolagents, so the agent loop, every tool call and every model call are
captured without a decorator anywhere in `src/`. Wrapping our own call sites
would have traced only the places we remembered to wrap, which is the blind spot
tracing exists to remove.

To trace the full evaluation running inside a Space, add the same three as Space
variables, with the secret key stored as a **secret** rather than a variable.

## Diagnostics

When a provider misbehaves, these answer three different questions:

```bash
python scripts/list_models.py gemini    # which model IDs does my key accept?
python scripts/check_models.py          # which of them work under real load?
python scripts/diagnose.py              # why is the active one failing?
```

`list_models.py` and `check_models.py` are deliberately separate: a provider
will list models it then refuses. `diagnose.py` prints the provider's raw
message alongside the agent's classification of it, which distinguishes a
per-minute limit from a daily quota from a bad key.

## Deploying to a HuggingFace Space

1. Create a Space with the Gradio SDK and clone it.
2. Copy the repository contents in, commit and push.
3. Add binary attachment types to `.gitattributes` for Git LFS if you include
   fixtures — Spaces reject binaries that are not LFS-tracked, and the default
   template does not cover `.mp3`, `.xlsx` or `.png`.
4. Under **Settings → Variables and secrets**, add `MODEL_BACKEND` and the key
   for a hosted provider. A free Space has no GPU, so the local backend cannot
   run there.
5. Make the Space public if the code needs to be inspectable.
