"""Submit previously computed answers to the course scoring API.

Deliberately separate from the run: producing answers and submitting them are
different actions, and merging them would force a full re-run (an hour of
compute on local models) just to retry a failed POST.

Usage:
    python scripts/submit.py --user YOUR_HF_USERNAME --space <url>
    python scripts/submit.py --user YOUR_HF_USERNAME --space <url> --confirm
"""

import argparse
import json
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

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from src import gaia_api
from src.answer import normalize

RESULTS_FILE = "data/results.json"
FALLBACK = "unknown"
MAX_ANSWER_LENGTH = 500


def answer_for(record):
    """Re-normalize from the stored raw output rather than trusting the field.

    The results file was written by whichever version of the normalizer existed
    at the time. Re-applying the current one picks up later improvements
    without re-running the agent.
    """
    if not record:
        return ""
    raw = record.get("raw") or ""
    if raw:
        renormalized = normalize(raw)
        if renormalized:
            return renormalized
    return (record.get("answer") or "").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="your HuggingFace username")
    parser.add_argument("--space", required=True,
                        help="public URL of the Space holding this code")
    parser.add_argument("--confirm", action="store_true",
                        help="without this it only prints what would be sent")
    args = parser.parse_args()

    if not os.path.exists(RESULTS_FILE):
        print(f"{RESULTS_FILE} not found. Run scripts/run_local.py first.")
        sys.exit(1)

    with open(RESULTS_FILE, encoding="utf-8") as handle:
        results = json.load(handle)

    tasks = gaia_api.get_questions()
    by_id = {r["task_id"]: r for r in results}

    # Iterating the API's task list rather than the results file surfaces any
    # missing answer instead of quietly submitting an incomplete payload.
    answers, missing, trimmed = [], [], []
    for task in tasks:
        text = answer_for(by_id.get(task["task_id"]))
        if not text:
            text = FALLBACK          # never submit empty: zero chance of a hit
            missing.append(task["task_id"])
        if len(text) > MAX_ANSWER_LENGTH:
            # No GAIA answer is a long text. Sending one cannot score and may
            # upset the endpoint.
            text = FALLBACK
            trimmed.append(task["task_id"])
        answers.append({"task_id": task["task_id"], "submitted_answer": text})

    correct = sum(1 for r in results if r.get("correct"))
    scored = sum(1 for r in results if r.get("correct") is not None)

    print(f"User        : {args.user}")
    print(f"Code        : {args.space}")
    print(f"Answers     : {len(answers)} of {len(tasks)} tasks")
    if scored:
        print(f"Local score : {correct}/{scored} ({100 * correct / scored:.0f}%)")
    for label, ids in (("no answer", missing), ("too long", trimmed)):
        if ids:
            print(f"Sent as '{FALLBACK}' ({label}): {', '.join(i[:8] for i in ids)}")

    print("\nWould submit:")
    for entry in answers:
        mark = "OK" if (by_id.get(entry["task_id"]) or {}).get("correct") else "  "
        print(f"  {mark} {entry['task_id'][:8]}  {entry['submitted_answer'][:70]!r}")

    if not args.confirm:
        print("\n--- DRY RUN: nothing was sent ---")
        print("Add --confirm to submit for real")
        return

    print("\nSubmitting...")
    try:
        outcome = gaia_api.submit(args.user, args.space, answers)
    except Exception as exc:
        print(f"Submission failed: {exc}")
        # The response body says far more than the status code.
        body = getattr(getattr(exc, "response", None), "text", None)
        if body:
            print(f"\nServer response:\n{body[:800]}")
        print("\nA 500 is a server-side error, not a problem with the payload.")
        print("It is usually transient: wait a few minutes and retry.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print(f"User  : {outcome.get('username')}")
    print(f"SCORE : {outcome.get('score', 'N/A')}%  "
          f"({outcome.get('correct_count', '?')}/"
          f"{outcome.get('total_attempted', '?')} correct)")
    print(f"Message: {outcome.get('message', '')}")


if __name__ == "__main__":
    main()
