"""Optional tracing, so a run can be inspected after it happens.

The agent's failure modes are not exceptions. A provider rotates, a tool returns
an error message that reads like data, a step budget runs out -- and the run
finishes, reports a number, and gives no way to ask why. The console log answers
that for one run in front of you; it does not answer what a question costs, how
long a step takes, or how often each class of provider failure actually fires.

Everything here is optional and off by default. Without LANGFUSE_PUBLIC_KEY and
LANGFUSE_SECRET_KEY in the environment, `start_tracing()` returns a line saying
so and the agent behaves exactly as it does today -- no imports attempted, no
network, no measurable overhead. That matters because the benchmark run this
repository reports was made without any of this, and a reviewer cloning the
repository must not need a Langfuse account to reproduce it.

Instrumentation is not hand-written. `openinference-instrumentation-smolagents`
patches smolagents itself, so the agent loop, every tool call and every model
call are captured without a decorator anywhere in src/. The alternative --
wrapping our own call sites -- would have traced only the places we remembered
to wrap, which is exactly the blind spot tracing is meant to remove.
"""

import os

# The public cloud default. Langfuse's US and EU regions are different hosts, so
# a wrong one fails authentication rather than silently sending nowhere.
DEFAULT_HOST = "https://cloud.langfuse.com"

_client = None


def _brief(exc, width: int = 120) -> str:
    """One line. SDK errors here carry a whole HTTP response, headers and all."""
    text = " ".join(str(exc).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def host() -> str:
    """Langfuse's own snippet calls this LANGFUSE_BASE_URL; its SDK reads
    LANGFUSE_HOST. Accept both, so copying either one works."""
    return (os.environ.get("LANGFUSE_HOST")
            or os.environ.get("LANGFUSE_BASE_URL")
            or DEFAULT_HOST)


def is_configured() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY")
                and os.environ.get("LANGFUSE_SECRET_KEY"))


def start_tracing(release: str = None) -> str:
    """Turn tracing on if it is configured. Returns a line worth printing.

    Never raises. A misconfigured tracer must not be able to stop a run: the
    point of the run is the benchmark, and observability is a lens on it.
    """
    global _client

    if not is_configured():
        missing = [name for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
                   if not os.environ.get(name)]
        return f"tracing off ({', '.join(missing)} not set)"

    try:
        from langfuse import Langfuse
        from openinference.instrumentation.smolagents import (
            SmolagentsInstrumentor,
        )
    except ImportError as exc:
        return (f"tracing off (not installed: {exc.name}). "
                "pip install -r requirements-observability.txt")

    try:
        _client = Langfuse(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            host=host(),
            release=release,
        )
    except Exception as exc:
        _client = None
        return f"tracing off ({type(exc).__name__}: {_brief(exc)})"

    # Checked here rather than discovered at the end of a twenty-question run
    # that turns out to have sent nothing. auth_check raises on a rejection
    # instead of returning False, and the exception carries the entire HTTP
    # response -- headers included -- which is not a console line.
    try:
        authorised = _client.auth_check()
    except Exception as exc:
        _client = None
        if "401" in str(exc) or "Unauthorized" in type(exc).__name__:
            return (f"tracing off (credentials rejected by {host()} -- wrong "
                    "keys, or the wrong region: Langfuse US and EU are "
                    "different hosts)")
        return f"tracing off ({type(exc).__name__}: {_brief(exc)})"

    if not authorised:
        _client = None
        return f"tracing off (credentials rejected by {host()})"

    try:
        SmolagentsInstrumentor().instrument()
    except Exception as exc:
        _client = None
        return f"tracing off (instrumentation failed: {_brief(exc)})"

    return f"tracing on -> {host()}"


def flush() -> None:
    """Send whatever is still buffered.

    Spans are batched, so a run that ends promptly can exit with its last
    question unsent. Never raises: a failure to deliver telemetry is not a
    reason to fail a run that already produced its answers.
    """
    if _client is None:
        return
    try:
        _client.flush()
    except Exception as exc:
        print(f"[trace] flush failed: {type(exc).__name__}: {exc}")


def trace_url() -> str | None:
    """Where to look, once there is something to look at."""
    if _client is None:
        return None
    return host()
