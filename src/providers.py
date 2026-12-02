"""LLM provider selection and failure handling.

The agent runs against several providers behind one interface. Which one is
active is decided by the MODEL_BACKEND environment variable or the --backend
flag; nothing downstream (tools, normalizer, runner) knows the difference.

That indirection was not speculative design. Over a single development day the
provider layer failed five distinct ways -- no account credit, exhausted
monthly quota, a retired model ID, a model with no free tier at all, and
per-minute token limits smaller than one request. Each failure needed a
different response, and telling them apart is most of what this module does.
"""

import os
import re
import time

from smolagents import HfApiModel, LiteLLMModel

def active_backend() -> str:
    """The backend MODEL_BACKEND names, read at call time.

    This was a module-level constant. Binding it at import forced both entry
    points to write the environment before importing this module -- an
    import-order dependency that is invisible until it silently selects the
    wrong provider -- and made the dispatch in build_model() unreachable from a
    test without reimporting the module.
    """
    return os.environ.get("MODEL_BACKEND", "ollama").lower()

MAX_ATTEMPTS = 6
DEFAULT_WAIT_SECONDS = 20
SATURATION_WAIT_SECONDS = 15


# ---------------------------------------------------------------------------
# Backend configuration
# ---------------------------------------------------------------------------

# Ollama runs on the local machine. No key, no quota, no rate limit -- the only
# backend that does not depend on a third party staying up. It produced the
# 12/20 benchmark result. Slower than a hosted API and limited by local VRAM,
# which is the trade accepted here.
OLLAMA_MODEL_ID = os.environ.get("OLLAMA_MODEL_ID", "ollama_chat/qwen2.5-coder:32b")
OLLAMA_MAX_TOKENS = int(os.environ.get("OLLAMA_MAX_TOKENS", "2048"))
# Ollama silently truncates context to 4096 tokens by default. The agent prompt
# (smolagents system prompt + tool schemas + formatting rules) is around 7,500,
# so without raising this the model receives a cut prompt and answers nonsense
# with no error anywhere. This is the single most important local setting.
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "32768"))
# Ollama's default of 1.1 is not enough to stop degeneration loops on smaller
# models: one run repeated the same comment block until it exhausted the token
# budget without ever closing the code fence.
OLLAMA_REPEAT_PENALTY = float(os.environ.get("OLLAMA_REPEAT_PENALTY", "1.18"))

# Gemini's free tier allows large requests but caps requests per model per day,
# so the pool size is the real budget: N usable models means N * 20 requests.
GEMINI_MODEL_ID = os.environ.get("GEMINI_MODEL_ID", "gemini/gemini-flash-latest")
GEMINI_MAX_TOKENS = 8192
# Only the first five were verified against the real agent prompt; the rest come
# from the account's model catalogue and are unconfirmed. Run scripts/
# check_models.py to prune the ones that do not answer.
GEMINI_POOL = [
    "gemini/gemini-flash-latest",
    "gemini/gemini-3.7-flash",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3-flash-preview",
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-2.5-flash-lite",
    "gemini/gemini-flash-lite-latest",
]
# Pro-tier Gemini models report "limit: 0" on the free tier: they exist and are
# listed by the API, but carry no free allowance at all. Do not add them here
# expecting a quota that never existed.

# Groq is kept because its constraint is worth knowing, not because it works
# here. Two independent blockers, both measured:
#   - gpt-oss models emit native tool calls; a smolagents CodeAgent declares no
#     tools, so Groq rejects the request with "Tool choice is none, but model
#     called a tool". The most capable model in the catalogue is the least
#     usable for this agent architecture.
#   - the free tier allows 8,000 tokens per minute while one agent request
#     needs about 11,500. No amount of waiting makes that fit.
# A paid Groq tier lifts the second limit; the first is architectural.
GROQ_MODEL_ID = os.environ.get("GROQ_MODEL_ID", "groq/qwen/qwen3.6-27b")
GROQ_MAX_TOKENS = int(os.environ.get("GROQ_MAX_TOKENS", "4096"))
GROQ_POOL = ["groq/qwen/qwen3.6-27b"]

# Paid, no practical quota ceiling. Claude 5 models reject temperature, top_p
# and top_k with a 400, and disabling extended thinking makes them occasionally
# emit tool calls as plain text -- the turn completes cleanly and the tool never
# runs, which is worse than an error. Neither is set here on purpose.
ANTHROPIC_MODEL_ID = os.environ.get("ANTHROPIC_MODEL_ID", "anthropic/claude-sonnet-5")
ANTHROPIC_MAX_TOKENS = 16000

# HuggingFace Inference: free but with a small monthly credit that one agent run
# exhausts. Kept as a fallback path rather than a practical option.
HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "Qwen/Qwen2.5-Coder-32B-Instruct")
HF_MAX_TOKENS = 4096

POOLS = {"gemini": GEMINI_POOL, "groq": GROQ_POOL}

MAX_TOKENS = {
    "ollama": OLLAMA_MAX_TOKENS,
    "gemini": GEMINI_MAX_TOKENS,
    "groq": GROQ_MAX_TOKENS,
    "anthropic": ANTHROPIC_MAX_TOKENS,
    "hf": HF_MAX_TOKENS,
}


def active_model_id() -> str:
    return {
        "ollama": OLLAMA_MODEL_ID,
        "gemini": GEMINI_MODEL_ID,
        "groq": GROQ_MODEL_ID,
        "anthropic": ANTHROPIC_MODEL_ID,
    }.get(active_backend(), HF_MODEL_ID)


# ---------------------------------------------------------------------------
# Failure classification
# ---------------------------------------------------------------------------

def classify_error(exc):
    """Decide what a provider failure actually calls for.

    Returns one of:
        "minute"    per-minute limit -- waiting works, the window resets
        "day"       daily quota spent -- waiting is wasted, rotate now
        "saturated" provider-side outage -- rotate now
        "oversized" request larger than the whole limit -- rotate now
        None        not transient, let it propagate

    The distinction matters more than it looks. Treating a daily quota as a
    per-minute limit cost five consecutive one-minute sleeps per question
    before failing anyway. The useful question is not "did it fail?" but
    "will it work if I try again?".

    Classification reads the message text rather than the HTTP status because
    the first three arrive as 429 or 503 and are indistinguishable by code.
    """
    text = str(exc)
    lowered = text.lower()

    # A model with no free allowance at all, not one that ran out.
    if "limit: 0" in lowered:
        return None

    # The request alone exceeds the entire per-minute budget. This arrives with
    # a 429 but is not transient: waiting does not shrink the request.
    #
    # 413 is matched with word boundaries for the same reason 500-504 are below.
    # As a bare substring it fires on "limit 4130 tokens per minute", which is a
    # per-minute limit that should wait -- and because this branch is evaluated
    # before the rate-limit one, that message never reached the right verdict:
    # it rotated a healthy model and marked it spent for the rest of the run.
    oversized = ("request too large", "reduce your message size",
                 "payload too large", "context length", "maximum context")
    if any(marker in lowered for marker in oversized) or re.search(r"\b413\b", text):
        return "oversized"

    # Providers word rate limits differently: Gemini says RESOURCE_EXHAUSTED,
    # Groq says "Rate limit reached". Compared lowercased to avoid depending on
    # each vendor's capitalisation.
    rate_limited = ("429", "resource_exhausted", "rate limit", "ratelimit",
                    "too many requests", "quota exceeded")
    if any(marker in lowered for marker in rate_limited):
        per_day = ("perday", "per day", "(rpd)", "(tpd)", "daily limit",
                   "inputtokenspermodelperday")
        return "day" if any(marker in lowered for marker in per_day) else "minute"

    # Server-side errors. Status codes are matched with word boundaries: a
    # message reading "Limit 500000" contains "500" and was previously
    # misclassified as an outage.
    outage_words = ("unavailable", "overloaded", "high demand",
                    "service unavailable", "internal server error",
                    "bad gateway", "gateway timeout", "try again later")
    if any(marker in lowered for marker in outage_words):
        return "saturated"
    return "saturated" if re.search(r"\b(500|502|503|504)\b", text) else None


def summarise_error(exc, width=160):
    """One-line provider message, for logs that are worth reading.

    An earlier version printed only "waiting 20s", which made it impossible to
    tell a token limit from a request limit, or a working retry from a stuck
    loop. A silent retry cannot be debugged.
    """
    text = " ".join(str(exc).split())
    for marker in ('"message":"', "Error: ", "Exception - "):
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    return text[:width]


def suggested_wait(exc, kind):
    """Honour the delay the provider asks for, when it names one.

    Gemini sends "retryDelay": "49s"; Groq writes "Please try again in 6.6s".
    Using the real number instead of a fixed guess avoids waiting 20 seconds
    when 7 would do, which adds up across a full benchmark run.
    """
    patterns = (
        r'"?retryDelay"?[:\s"]+(\d+(?:\.\d+)?)',
        r"(?:retry|try again) in (\d+(?:\.\d+)?)\s*s",
        r"(?:retry|try again) in (\d+(?:\.\d+)?)",
    )
    for pattern in patterns:
        match = re.search(pattern, str(exc), re.IGNORECASE)
        if match:
            return min(int(float(match.group(1))) + 2, 90)
    return SATURATION_WAIT_SECONDS if kind == "saturated" else DEFAULT_WAIT_SECONDS


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class PooledModel(LiteLLMModel):
    """A LiteLLM model that spreads load across a pool and survives outages.

    On a free tier the scarce resource is requests, not tokens: Gemini allows
    20 per model per day. A pool of N usable models is therefore a budget of
    N * 20, but only if the code spends it evenly. Three behaviours follow:

    - Round-robin between questions, so no single model empties while the rest
      sit untouched.
    - Daily quota or provider outage rotates immediately and marks the model
      spent for the rest of the run.
    - Per-minute limits wait, because that window does reset on its own.

    From the agent's perspective this is an ordinary model object.
    """

    def __init__(self, *args, pool=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool = list(pool or [])
        if self.model_id not in self._pool:
            self._pool.insert(0, self.model_id)
        self._spent = set()
        self._cursor = self._pool.index(self.model_id)

    def available(self):
        return [model for model in self._pool if model not in self._spent]

    def _rotate(self, reason):
        """Move to the next available model. False when none are left."""
        self._spent.add(self.model_id)
        remaining = self.available()
        if not remaining:
            print("  [rotation] no models left with quota in this run")
            return False
        previous = self.model_id
        self.model_id = remaining[0]
        print(f"  [rotation] {previous} {reason} -> using {self.model_id} "
              f"({len(remaining)} available)")
        return True

    def next_question(self):
        """Advance the round-robin cursor. Called by the runner per question."""
        remaining = self.available()
        if remaining:
            self._cursor = (self._cursor + 1) % len(remaining)
            self.model_id = remaining[self._cursor]

    def __call__(self, *args, **kwargs):
        for attempt in range(MAX_ATTEMPTS):
            try:
                return super().__call__(*args, **kwargs)
            except Exception as exc:
                kind = classify_error(exc)
                if kind is None or attempt == MAX_ATTEMPTS - 1:
                    raise

                if kind in ("day", "saturated", "oversized"):
                    reason = {"day": "out of daily quota",
                              "saturated": "saturated",
                              "oversized": "rejects requests this size"}[kind]
                    if kind == "oversized":
                        print(f"  [oversized request] {summarise_error(exc, 110)}")
                    if self._rotate(reason):
                        continue
                    raise

                wait = suggested_wait(exc, kind)
                print(f"  [per-minute limit] waiting {wait}s "
                      f"({attempt + 1}/{MAX_ATTEMPTS}) - {summarise_error(exc)}")
                time.sleep(wait)


def _require(variable, where):
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(
            f"{variable} is not set. Get a key at {where} and export it:\n"
            f'  $env:{variable} = "..."      (PowerShell)\n'
            f'  export {variable}="..."      (bash)'
        )
    return value


def build_model(backend: str = None):
    """Return the model for a backend, with the same interface for all of them.

    `backend` defaults to whatever MODEL_BACKEND names. Passing it explicitly is
    what makes the dispatch testable.
    """
    backend = (backend or active_backend()).lower()

    if backend == "ollama":
        # No pool and no retries: this runs locally, so there is no quota to
        # exhaust and no third party to wait for. A failure here is real.
        return LiteLLMModel(
            model_id=OLLAMA_MODEL_ID,
            max_tokens=OLLAMA_MAX_TOKENS,
            api_base=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            num_ctx=OLLAMA_NUM_CTX,
            repeat_penalty=OLLAMA_REPEAT_PENALTY,
        )

    if backend == "gemini":
        _require("GEMINI_API_KEY", "https://aistudio.google.com/apikey")
        return PooledModel(model_id=GEMINI_MODEL_ID,
                           max_tokens=GEMINI_MAX_TOKENS, pool=GEMINI_POOL)

    if backend == "groq":
        _require("GROQ_API_KEY", "https://console.groq.com/keys")
        return PooledModel(model_id=GROQ_MODEL_ID,
                           max_tokens=GROQ_MAX_TOKENS, pool=GROQ_POOL)

    if backend == "anthropic":
        _require("ANTHROPIC_API_KEY", "https://console.anthropic.com")
        return PooledModel(model_id=ANTHROPIC_MODEL_ID,
                           max_tokens=ANTHROPIC_MAX_TOKENS)

    if backend == "hf":
        token = (os.environ.get("HF_TOKEN")
                 or os.environ.get("HUGGINGFACEHUB_API_TOKEN"))
        if not token:
            raise RuntimeError(
                "HF_TOKEN is not set. Get one at "
                "https://huggingface.co/settings/tokens")
        return HfApiModel(model_id=HF_MODEL_ID, token=token,
                          max_tokens=HF_MAX_TOKENS)

    raise RuntimeError(
        f"Unknown backend {backend!r}. "
        "Valid values: ollama, gemini, groq, anthropic, hf")
