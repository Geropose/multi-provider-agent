# Architecture

## System overview

```mermaid
flowchart TB
    subgraph external [External services]
        SCORE[Course scoring API<br/>questions + submission]
        WEB[DuckDuckGo + web pages]
        LLM[(LLM provider<br/>Ollama / Gemini / Groq /<br/>Anthropic / HF)]
    end

    subgraph entry [Entry points]
        RL[run_local.py]
        SUB[submit.py]
        APP[app.py]
    end

    subgraph core [Core - src/]
        API[gaia_api.py]
        AG[agent.py]
        PR[providers.py]
        TL[tools.py]
        AN[answer.py]
    end

    LOOP[CodeAgent loop<br/>smolagents]
    DATA[(data/<br/>fixtures, results,<br/>ground truth)]

    RL --> API
    APP --> API
    SUB --> API
    API <--> SCORE
    API -.fallback.-> DATA

    RL --> AG
    APP --> AG
    AG --> LOOP
    PR --> LOOP
    LOOP <--> TL
    LOOP <--> LLM
    TL --> WEB
    TL --> DATA

    LOOP --> AN
    AN --> RL
    AN --> SUB
    AN --> APP
    RL --> DATA
    SUB --> DATA
```

## Components

| Component | Responsibility | Input → Output | Authorship |
|---|---|---|---|
| `gaia_api.py` | Sole contact with the scoring server | task_id → local file path; answers → score | Original |
| `agent.py` | Prompt assembly, agent construction | question + attachment → prompt string → raw answer | Original |
| `providers.py` | Backend choice, failure classification, model rotation | exception → action (wait / rotate / propagate) | Original |
| `tools.py` | Six capabilities exposed to the agent | tool arguments → text observation | Original, wrapping third-party readers |
| `answer.py` | Exact-match normalization | raw agent output → bare value | Original |
| `CodeAgent` | The reasoning loop itself | prompt → tool calls → final answer | smolagents (third-party) |
| `PooledModel` | LiteLLM model with retry and rotation | chat messages → completion | Original, subclasses `LiteLLMModel` |

## End-to-end flow

1. **Fetch.** `gaia_api.get_questions()` returns 20 tasks. Five carry
   attachments.
2. **Resolve attachment.** `download_file()` tries `/files/{task_id}`, then
   falls back to `data/attachments/`. The API currently returns 404 for every
   attachment, so the fallback is the path actually taken.
3. **Assemble prompt.** `build_prompt()` combines formatting rules, the
   question, and either the attachment's *contents* (tabular and text formats)
   or its *path* (binary formats).
4. **Iterate.** The CodeAgent writes a Python block, executes it in a restricted
   interpreter, observes the result, repeats. It exits by calling
   `final_answer()` or by exhausting `MAX_STEPS`.
5. **Absorb provider failures.** `PooledModel.__call__` sits underneath every
   model call, waiting or rotating as classified.
6. **Normalize.** `answer.normalize()` reduces the raw output to a bare value.
7. **Score or submit.** `run_local.py` compares against GAIA's published
   answers; `submit.py` POSTs to the scoring API.

### Flow status

| Flow | Status |
|---|---|
| Web search → page read → answer | Fully working |
| Tabular attachment → inlined data → computed answer | Fully working |
| Python attachment → subprocess execution → answer | Fully working |
| Audio attachment → local transcription → answer | Fully working |
| Image attachment → vision model → answer | Working, but weak on the one image question in the set (a chess position, which needs an engine rather than vision) |
| PDF **at a URL** | **Not implemented.** `visit_page` runs HTML-to-markdown conversion over binary PDF content and returns garbage. One benchmark miss is directly attributable to this |
| Submission from the Space UI | Working, but only with a hosted backend configured; a free Space has no GPU for the local one |

## Architecture Decision Records

### ADR-1: Single agent with six tools, not a multi-agent system

**Context.** GAIA questions span web research, spreadsheets, audio, images and
code. A reference implementation studied before starting used eleven
specialised agents behind a routing manager.

**Options.** (a) One agent, one flat tool set. (b) Manager plus specialists,
routed by attachment type.

**Decision.** Single agent.

**Trade-offs.** Multi-agent gives each specialist a clean context and a short
prompt, which helps weaker models. It also multiplies the places a run can
break without adding capability. Every real bug in this project came from
scaffolding — a contract mismatch, a truncation limit, a missing import — and
each would have been harder to locate across eleven delegating agents. The
division pays off when a specialist needs its own long prompt; at six tools it
did not.

*This decision is documented, not inferred.*

### ADR-2: Formatting as a deterministic layer, not only an instruction

**Context.** GAIA grades by exact string match.

**Options.** (a) Instruct the model and trust it. (b) Post-process
deterministically. (c) Use a second LLM call to reformat.

**Decision.** Instruction plus deterministic post-processing, outside the agent.

**Trade-offs.** Option (a) fails under pressure: an observed run returned
`$89706.00` for a question whose answer was `89706.00`, having been explicitly
told not to include units. Option (c) costs a call per question and can
hallucinate. The deterministic layer is free, runs in microseconds and is
testable without a key — but it needs a maintained rule set, and each rule
came from an observed failure rather than from theory.

Keeping it outside the agent has a second benefit: the runner logs raw and
normalized output separately, which distinguishes a reasoning failure from a
formatting failure.

*This decision is documented, not inferred.*

### ADR-3: Inline tabular attachments into the prompt

**Context.** Attachments are named after the `task_id`, a 36-character UUID.

**Options.** (a) Pass the path and let the agent open the file. (b) Read the
file and inline its contents.

**Decision.** Inline for tabular and text formats, path for binary formats,
with a 30,000-character ceiling.

**Trade-offs.** Passing a path is cheaper in tokens and scales to any file size.
It also fails in a way that is hard to see: the model mistypes one character of
the UUID, `read_file` returns an error string, and the model parses that error
as if it were data and answers `0.00` with confidence. Inlining removes the
path from the problem and shows real column names from the first step. The cost
is that inlined content is replayed on every step, which is why the ceiling
exists and why binary formats still use paths.

A fuzzy path resolver (`_resolve_path`) was added as a second line of defence
for the formats that still pass paths.

*This decision is documented, not inferred.*

### ADR-4: Classify provider failures by intent, not by status code

**Context.** Five distinct provider failures observed in one development day,
three of which arrive as HTTP 429 or 503 and are indistinguishable by code.

**Decision.** Classify on message text into wait / rotate / propagate.

**Trade-offs.** String matching against vendor messages is brittle — a provider
rewording an error breaks classification silently. The alternative, treating all
429s alike, was measured: a daily quota misread as a per-minute limit cost five
consecutive one-minute sleeps per question before failing anyway. Brittleness
was accepted in exchange, and mitigated by falling back to *propagate* rather
than to *retry* when nothing matches, so an unrecognised error surfaces instead
of looping.

*This decision is documented, not inferred.*

### ADR-5: Local inference as the default backend

**Context.** Free hosted tiers proved unusable across three providers: monthly
credit exhausted after one question, 20 requests per model per day, and a
per-minute token limit smaller than one agent request.

**Decision.** Default to Ollama; hosted providers remain one flag away.

**Trade-offs.** Local inference is slower (roughly two minutes per question
against tens of seconds) and capped by available VRAM, so it runs a smaller
model than a hosted API would offer. In exchange there is no quota, no rate
limit and no dependency on a third party staying up — which is what allowed the
benchmark run to complete at all. The reported 60% comes from this path.

*This decision is documented, not inferred.*

### ADR-6: A pool of models as a quota budget

**Context.** Gemini's free tier caps requests per model per day, not per
account.

**Decision.** Keep a pool per provider, rotate round-robin between questions,
and mark models spent on daily-quota errors.

**Trade-offs.** Answers within one run may come from different models, so
quality is not uniform and results are less reproducible. For a benchmark run
that otherwise stops after two questions, finishing is worth more than
uniformity. This matters less under the local default, where the pool is a
single model.

*This decision is documented, not inferred.*

## Known limitations

**PDFs behind a URL are not handled.** `visit_page` markdownifies binary
content. The fix is to check `content-type` and route to `pypdf`; it is
responsible for one benchmark miss and is the highest-value improvement
outstanding.

**The tested surface is the deterministic one.** A `pytest` suite covers the
answer normalizer, provider failure classification, backend selection and the
model pool, and CI runs it on every push. What it does not cover is everything
that needs a live model or the network: the six tools, the agent loop, and
`gaia_api`. Coverage is not measured.

**Error classification depends on vendor wording.** See ADR-4.

**Six of eight Gemini pool models are unverified.** They come from the account's
catalogue but were never exercised against the real prompt. `check_models.py`
exists to prune them.

**Groq is wired but unusable on the free tier.** Two independent blockers
documented in `providers.py`: `gpt-oss` models emit native tool calls that a
CodeAgent cannot satisfy, and the token-per-minute ceiling is below one request.
Kept because the constraint is worth knowing and a paid tier lifts one of them.

**Attachments depend on a local copy.** The scoring API returns 404 for every
attachment, so `data/attachments/` is the real source. That directory is
git-ignored, so a fresh clone cannot answer attachment questions without
obtaining the files separately.

**The Space cannot run the default backend.** A free HuggingFace Space has no
GPU. Deployed, it needs a hosted provider and its key.

## What would be done differently

- **Write the diagnostics first.** `list_models.py`, `check_models.py` and
  `diagnose.py` were all written after losing time to a problem they would have
  identified in seconds. Every one of them exists because an identifier was
  typed from memory instead of queried.
- **Make smoke tests reproduce real conditions.** `check_models.py` originally
  probed with `"hi"` and five output tokens, reported five of five models
  usable, and every one failed on the first real question. A test that does not
  reproduce production gives false confidence, which is worse than no test.
- **Log the provider's message on every retry from the start.** The first retry
  implementation printed only `waiting 20s`, which made a working retry
  indistinguishable from a stuck loop and delayed a diagnosis by two attempts.
- **Add a `pytest` suite.** Done, after the fact. The regression cases lived in
  a `__main__` block that nothing ran; moving them out and writing the
  classification tests immediately surfaced a defect the ad-hoc checks had
  missed for months -- `413` was matched as a bare substring, so a per-minute
  ceiling reading `limit 4130 tokens per minute` was classified as an oversized
  request and rotated a healthy model away. The same word-boundary bug had
  already been found and fixed for `500`-`504` fifteen lines below, in the
  other list. Diagnosing a class of bug does not fix its other instances.
