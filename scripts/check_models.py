"""Check which models in the pool actually work under real conditions.

Listing is not enough: a provider will list models it then refuses for lack of
a free tier, and a model ID typed from memory only 404s once it is used.

The test sends the real agent prompt at the real max_tokens, not a token
greeting. An earlier version probed with "hi" and five output tokens, reported
five of five usable, and all five failed two minutes later on the first actual
question. A smoke test that does not reproduce real conditions does not give
confidence -- it gives false confidence, which is worse than no test.

    python scripts/check_models.py
"""

import os
import sys
import time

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
from src.agent import build_prompt


def classify(error):
    text = str(error).lower()
    if "limit: 0" in text:
        return "NO FREE TIER", "exists but carries no free allowance"
    if "does not exist" in text or "404" in text or "not_found" in text:
        return "NOT FOUND", "retired or mistyped ID"
    if "invalid api key" in text or "invalid_api_key" in text:
        return "BAD KEY", "check the environment variable"
    # The model emits native tool calls while a CodeAgent declares none:
    # incompatible by design, no amount of quota helps.
    if "tool choice is none" in text or "tool_use_failed" in text:
        return "INCOMPATIBLE", "emits native tool calls; unusable with CodeAgent"
    if "request too large" in text or "reduce your message size" in text:
        return "TOO SMALL", "per-minute limit is smaller than one agent request"
    if "per day" in text or "(rpd)" in text:
        return "DAILY QUOTA", "spent for today; resets tomorrow"
    if "429" in text or "rate limit" in text or "resource_exhausted" in text:
        return "MINUTE LIMIT", "transient; the agent retries on its own"
    return "OTHER", str(error)[:110].replace("\n", " ")


def main():
    backend = providers.active_backend()
    pool = providers.POOLS.get(backend)
    if not pool:
        print(f"Backend '{backend}' has no pool to check.")
        sys.exit(1)

    import litellm
    litellm.suppress_debug_info = True

    prompt = build_prompt("How many studio albums were published by Mercedes "
                          "Sosa between 2000 and 2009 (included)?")
    max_tokens = providers.MAX_TOKENS.get(backend, 4096)

    print(f"Backend: {backend}  |  checking {len(pool)} models")
    print(f"Real conditions: ~{len(prompt) // 4} token prompt, "
          f"max_tokens={max_tokens}\n")

    working = []
    for model in pool:
        try:
            litellm.completion(model=model, max_tokens=max_tokens,
                               messages=[{"role": "user", "content": prompt}])
            print(f"  WORKS           {model}")
            working.append(model)
        except Exception as exc:
            status, detail = classify(exc)
            print(f"  {status:<15} {model}")
            print(f"                  {detail}")
        time.sleep(2)   # do not trip the per-minute limit while testing

    print()
    if not working:
        print("None responded. Run scripts/list_models.py to see which IDs your")
        print("key accepts today, then update the pool in src/providers.py.")
        return

    print(f"{len(working)}/{len(pool)} usable.")
    dead = [m for m in pool if m not in working]
    if dead:
        print(f"\nRemove these from the {backend} pool in src/providers.py:")
        for model in dead:
            print(f"    {model}")


if __name__ == "__main__":
    main()
