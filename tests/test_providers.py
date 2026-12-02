"""Tests for provider failure classification.

`classify_error` decides whether a provider failure is worth waiting out,
worth rotating away from, or not transient at all. Getting that wrong is
expensive in a way that does not look like a bug: treating a spent daily quota
as a per-minute limit cost five consecutive sleeps per question before failing
anyway.

The function is pure -- it reads `str(exc)` and returns a verdict -- so these
tests need no network, no API key and no vendor SDK. The stand-in below is a
complete substitute for a real provider exception, because the real one is
only ever consumed as text.
"""

import pytest

from src.providers import (
    DEFAULT_WAIT_SECONDS,
    SATURATION_WAIT_SECONDS,
    PooledModel,
    active_backend,
    active_model_id,
    build_model,
    classify_error,
    suggested_wait,
    summarise_error,
)


class ProviderError(Exception):
    """Stands in for a vendor SDK exception. Only its str() is ever read."""


# ---------------------------------------------------------------------------
# Per-minute limits: waiting works, the window resets
# ---------------------------------------------------------------------------

MINUTE_MESSAGES = [
    "429 Too Many Requests",
    "RESOURCE_EXHAUSTED",
    "Rate limit reached for model qwen3.6-27b",
    "RateLimitError: too many requests",
    "Quota exceeded for requests per minute",
    # Groq words its per-minute ceiling with the delay attached.
    "Rate limit reached. Please try again in 6.6s",
]


@pytest.mark.parametrize("message", MINUTE_MESSAGES)
def test_per_minute_limits_wait(message):
    assert classify_error(ProviderError(message)) == "minute"


# ---------------------------------------------------------------------------
# Daily quota: waiting is wasted, rotate now
# ---------------------------------------------------------------------------

DAY_MESSAGES = [
    "429 RESOURCE_EXHAUSTED: quota exceeded, GenerateRequestsPerDay",
    "Rate limit reached: requests per day",
    "429 quota exceeded (RPD)",
    "429 quota exceeded (TPD)",
    "Rate limit reached, daily limit exceeded",
    "429 RESOURCE_EXHAUSTED InputTokensPerModelPerDay",
]


@pytest.mark.parametrize("message", DAY_MESSAGES)
def test_daily_quota_rotates(message):
    assert classify_error(ProviderError(message)) == "day"


def test_daily_quota_is_not_mistaken_for_a_minute_limit():
    """The distinction this module exists for.

    Both arrive as 429. Only the wording separates a window that resets in
    sixty seconds from one that resets tomorrow.
    """
    minute = ProviderError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
    day = ProviderError("429 RESOURCE_EXHAUSTED: rate limit exceeded, PerDay")
    assert classify_error(minute) == "minute"
    assert classify_error(day) == "day"


# ---------------------------------------------------------------------------
# Provider-side outage: rotate now
# ---------------------------------------------------------------------------

SATURATED_MESSAGES = [
    "503 Service Unavailable",
    "The model is overloaded. Please try again later",
    "502 Bad Gateway",
    "504 Gateway Timeout",
    "500 Internal Server Error",
    "The service is experiencing high demand",
]


@pytest.mark.parametrize("message", SATURATED_MESSAGES)
def test_outages_rotate(message):
    assert classify_error(ProviderError(message)) == "saturated"


def test_status_codes_match_on_word_boundaries():
    """A documented regression.

    "Limit 500000" contains "500" and was once classified as an outage, which
    rotated a perfectly healthy model away on every request.
    """
    assert classify_error(ProviderError("Limit 500000 tokens")) is None
    assert classify_error(ProviderError("500 Internal Server Error")) == "saturated"


# ---------------------------------------------------------------------------
# Oversized request: no amount of waiting shrinks it
# ---------------------------------------------------------------------------

OVERSIZED_MESSAGES = [
    "Request too large for model",
    "Please reduce your message size and try again",
    "413 Payload Too Large",
    "This model's maximum context length is 8192 tokens",
    "Error: context length exceeded",
]


@pytest.mark.parametrize("message", OVERSIZED_MESSAGES)
def test_oversized_requests_rotate(message):
    assert classify_error(ProviderError(message)) == "oversized"


def test_oversized_wins_over_the_rate_limit_it_arrives_as():
    """Groq sends this as a 429. It is not transient: the request is the problem."""
    exc = ProviderError(
        "429 Rate limit reached: request too large, "
        "reduce your message size (11500 > 8000 TPM)"
    )
    assert classify_error(exc) == "oversized"


def test_413_matches_on_word_boundaries():
    """The same regression as the status codes above, in the other list.

    413 was still a bare substring here long after 500-504 had been given word
    boundaries. Because this branch is evaluated before the rate-limit one, any
    per-minute ceiling whose digits happened to contain 413 -- "limit 4130
    tokens per minute" -- never reached the right verdict: it rotated a healthy
    model away and marked it spent for the rest of the run.
    """
    assert classify_error(
        ProviderError("Rate limit reached: limit 4130 tokens per minute")
    ) == "minute"
    assert classify_error(ProviderError("Quota exceeded: 41300 TPM")) == "minute"
    # A real 413 still has to be caught, and this wording is not covered by any
    # of the phrase markers.
    assert classify_error(
        ProviderError("Error code: 413 - Request entity too large")
    ) == "oversized"


# ---------------------------------------------------------------------------
# Backend selection: read when asked, not when imported
# ---------------------------------------------------------------------------

# These tests exist because of what they used to be impossible to write.
# MODEL_BACKEND was read into a module-level constant, so switching backends in
# a test meant reimporting the module, and both entry points had to write the
# environment before their imports -- an ordering dependency that fails
# silently, by selecting the wrong provider rather than by raising.

BACKENDS = ["ollama", "gemini", "groq", "anthropic", "hf"]


def test_the_backend_is_read_at_call_time(monkeypatch):
    monkeypatch.setenv("MODEL_BACKEND", "groq")
    assert active_backend() == "groq"
    monkeypatch.setenv("MODEL_BACKEND", "gemini")
    assert active_backend() == "gemini"


def test_the_backend_defaults_to_ollama(monkeypatch):
    """The local backend is the default: it costs nothing and needs no key."""
    monkeypatch.delenv("MODEL_BACKEND", raising=False)
    assert active_backend() == "ollama"


def test_the_backend_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("MODEL_BACKEND", "GeMiNi")
    assert active_backend() == "gemini"


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_backend_names_a_model(monkeypatch, backend):
    monkeypatch.setenv("MODEL_BACKEND", backend)
    model_id = active_model_id()
    assert model_id and isinstance(model_id, str)


@pytest.mark.parametrize("backend,variable", [
    ("gemini", "GEMINI_API_KEY"),
    ("groq", "GROQ_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("hf", "HF_TOKEN"),
])
def test_each_backend_asks_for_its_own_key(monkeypatch, backend, variable):
    """Dispatch is verified by which key the failure names.

    No network and no credentials: the point is that the request reached the
    right branch, and the missing-key error is the cheapest proof of that.
    """
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY",
                 "HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError) as excinfo:
        build_model(backend=backend)
    assert variable in str(excinfo.value)


def test_an_explicit_backend_overrides_the_environment(monkeypatch):
    monkeypatch.setenv("MODEL_BACKEND", "ollama")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as excinfo:
        build_model(backend="groq")
    assert "GROQ_API_KEY" in str(excinfo.value)


def test_an_unknown_backend_says_which_ones_exist(monkeypatch):
    with pytest.raises(RuntimeError) as excinfo:
        build_model(backend="chirimoya")
    message = str(excinfo.value)
    assert "chirimoya" in message
    for backend in BACKENDS:
        assert backend in message


# ---------------------------------------------------------------------------
# Not transient: let it propagate
# ---------------------------------------------------------------------------

NON_TRANSIENT_MESSAGES = [
    "AuthenticationError: invalid API key",
    "401 Unauthorized",
    "404 model not found",
    "NotFoundError: the model gemini/retired-model does not exist",
    "ValueError: something entirely unrelated",
    "",
]


@pytest.mark.parametrize("message", NON_TRANSIENT_MESSAGES)
def test_non_transient_errors_propagate(message):
    assert classify_error(ProviderError(message)) is None


def test_a_model_with_no_free_allowance_is_not_a_spent_quota():
    """Pro-tier models report "limit: 0": they never had an allowance.

    Rotating or waiting are both wrong -- the model will never answer on this
    tier, so the error has to propagate. Checked before the rate-limit rules
    because the message also carries 429 wording.
    """
    exc = ProviderError("429 RESOURCE_EXHAUSTED: quota exceeded, limit: 0, PerDay")
    assert classify_error(exc) is None


def test_classification_ignores_the_exception_type():
    """Verdicts come from the message, because vendors share no exception base."""
    message = "503 Service Unavailable"

    class VendorSpecificError(Exception):
        pass

    assert (classify_error(ProviderError(message))
            == classify_error(VendorSpecificError(message))
            == classify_error(RuntimeError(message))
            == "saturated")


def test_classification_is_case_insensitive():
    assert classify_error(ProviderError("SERVICE UNAVAILABLE")) == "saturated"
    assert classify_error(ProviderError("Request Too Large")) == "oversized"


# ---------------------------------------------------------------------------
# Wait duration: honour the delay the provider names
# ---------------------------------------------------------------------------

def test_gemini_retry_delay_is_honoured():
    """Gemini sends "retryDelay": "49s". Two seconds of margin are added."""
    exc = ProviderError('{"error": {"details": [{"retryDelay": "49s"}]}}')
    assert suggested_wait(exc, "minute") == 51


def test_groq_retry_delay_is_honoured():
    exc = ProviderError("Rate limit reached. Please try again in 6.6s")
    assert suggested_wait(exc, "minute") == 8


def test_an_absurd_retry_delay_is_capped():
    exc = ProviderError('"retryDelay": "3600s"')
    assert suggested_wait(exc, "minute") == 90


def test_wait_falls_back_per_kind_when_no_delay_is_named():
    bare = ProviderError("429 Too Many Requests")
    assert suggested_wait(bare, "minute") == DEFAULT_WAIT_SECONDS
    assert suggested_wait(bare, "saturated") == SATURATION_WAIT_SECONDS


# ---------------------------------------------------------------------------
# Log line: a silent retry cannot be debugged
# ---------------------------------------------------------------------------

def test_summarise_extracts_the_vendor_message():
    exc = ProviderError('litellm.APIError: {"message":"Rate limit reached"}')
    assert summarise_error(exc).startswith("Rate limit reached")


def test_summarise_collapses_whitespace_and_truncates():
    exc = ProviderError("a  \n  b " + "c" * 400)
    summary = summarise_error(exc, width=20)
    assert len(summary) == 20
    assert summary.startswith("a b ")


# ---------------------------------------------------------------------------
# Pool bookkeeping: the budget is N models * their daily allowance
# ---------------------------------------------------------------------------

def make_pool():
    """A PooledModel over a fake pool.

    Constructing one touches no network and needs no key: the base class only
    reaches a provider when called, and these tests never call it.
    """
    return PooledModel(model_id="fake/a", pool=["fake/a", "fake/b", "fake/c"])


def test_the_active_model_is_always_in_the_pool():
    model = PooledModel(model_id="fake/z", pool=["fake/a"])
    assert "fake/z" in model.available()


def test_rotation_marks_a_model_spent_for_the_rest_of_the_run():
    model = make_pool()
    assert model._rotate("out of daily quota") is True
    assert model.model_id == "fake/b"
    assert "fake/a" not in model.available()


def test_rotation_reports_failure_when_the_pool_is_exhausted():
    model = PooledModel(model_id="fake/only", pool=["fake/only"])
    assert model._rotate("out of daily quota") is False
    assert model.available() == []


def test_round_robin_spreads_questions_across_the_pool():
    """Even spending is the point: one model draining first wastes the rest."""
    model = make_pool()
    seen = []
    for _ in range(len(model.available())):
        model.next_question()
        seen.append(model.model_id)
    assert set(seen) == {"fake/a", "fake/b", "fake/c"}


def test_round_robin_never_returns_a_spent_model():
    model = make_pool()
    model._rotate("out of daily quota")
    for _ in range(6):
        model.next_question()
        assert model.model_id != "fake/a"
