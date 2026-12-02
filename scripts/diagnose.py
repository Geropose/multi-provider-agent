"""Diagnose the active provider: what limits apply and how they are classified.

Sends a minimal request and a full-size one, and prints the provider's RAW
message next to the classification src/providers.py assigns it. Answers the
question a status code alone cannot: is this a per-minute limit, a daily quota,
an outage, or a configuration mistake.

    python scripts/diagnose.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# .env is read here rather than in a library module: an import with a side
# effect on the environment is the kind of thing that works until two entry
# points disagree about the order they run in. Values already exported win.
try:
    from dotenv import load_dotenv

    load_dotenv(override=False)
except ImportError:
    pass

from src import providers
from src.agent import build_prompt, default_max_steps

ACTIONS = {
    "minute": "wait (the window resets on its own)",
    "day": "rotate model now (waiting does not help)",
    "saturated": "rotate model now (the model is down)",
    "oversized": "rotate model now (the request exceeds the whole limit)",
    None: "propagate the error (not transient)",
}


def probe(model, messages, label, max_tokens=20):
    import litellm
    litellm.suppress_debug_info = True

    print(f"\n--- {label} ---")
    try:
        response = litellm.completion(model=model, messages=messages,
                                      max_tokens=max_tokens)
        usage = getattr(response, "usage", None)
        print("  WORKS")
        if usage:
            print(f"  tokens: in={usage.prompt_tokens} out={usage.completion_tokens}")
        return True
    except Exception as exc:
        kind = providers.classify_error(exc)
        print(f"  FAILS   classified as: {kind}")
        print(f"          agent will: {ACTIONS[kind]}")
        if kind == "minute":
            print(f"          would wait: {providers.suggested_wait(exc, kind)}s")
        print("\n  RAW PROVIDER MESSAGE:")
        for line in str(exc).splitlines()[:14]:
            print(f"    {line[:150]}")
        return False


def main():
    backend = providers.active_backend()
    model = providers.active_model_id()
    max_tokens = providers.MAX_TOKENS.get(backend, 4096)

    print(f"backend   : {backend}")
    print(f"model     : {model}")
    print(f"max_steps : {default_max_steps()}")

    prompt = build_prompt("How many studio albums were published by Mercedes "
                          "Sosa between 2000 and 2009 (included)?")
    print(f"\nThe instruction block is {len(prompt)} characters "
          f"(~{len(prompt) // 4} tokens), sent on every step and growing with "
          f"history.")
    print(f"The agent requests max_tokens={max_tokens} per call. Several "
          f"providers count that reservation against the per-minute limit even "
          f"when the reply is far shorter, so both sizes are tested.")

    small_ok = probe(model, [{"role": "user", "content": "hi"}],
                     "A) minimal request, max_tokens=20")
    full_ok = probe(model, [{"role": "user", "content": prompt}],
                    f"B) real prompt, max_tokens={max_tokens}",
                    max_tokens=max_tokens)
    reduced_ok = True
    if small_ok and not full_ok:
        reduced_ok = probe(model, [{"role": "user", "content": prompt}],
                           "C) same prompt, max_tokens=1024", max_tokens=1024)

    print("\n" + "=" * 60)
    if small_ok and full_ok:
        print("Both sizes work. If runs still fail, the cause is cumulative:")
        print("history grows step by step until it crosses the limit.")
    elif small_ok and reduced_ok and not full_ok:
        print("DIAGNOSIS: the problem is max_tokens, not the prompt.")
        print(f"{max_tokens} fails and 1024 works, so the provider reserves the")
        print("output budget against your per-minute limit.")
        print(f'\nFix:  $env:{backend.upper()}_MAX_TOKENS = "1024"')
    elif small_ok:
        print("Small requests work, the real prompt does not, even with a low")
        print("max_tokens. The limit is on INPUT tokens.")
        print("Options: a model with a higher ceiling, or a shorter prompt.")
    else:
        print("Not even a minimal request works. Read the raw message above:")
        print("it distinguishes a daily quota, a rate limit, and a bad key.")


if __name__ == "__main__":
    main()
