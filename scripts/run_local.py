"""Run the agent locally and score it, without submitting anything.

Three purposes:
  1. Iterate without spending submissions, which are limited.
  2. Measure the real score against GAIA's published answers.
  3. Separate reasoning failures from formatting failures, by logging the raw
     output alongside the normalized one.

Usage:
    python scripts/run_local.py --backend ollama
    python scripts/run_local.py --backend ollama --pending
    python scripts/run_local.py --task <id>
    python scripts/run_local.py --limit 3 --quiet
"""

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# .env is read here rather than in a library module: an import with a side
# effect on the environment is the kind of thing that works until two entry
# points disagree about the order they run in. Values already exported win.
try:
    from dotenv import load_dotenv

    load_dotenv(override=False)
except ImportError:
    pass

# Windows consoles default to cp1252: printing a question containing a
# non-Latin character raises UnicodeEncodeError and kills the whole run.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from src import gaia_api, observability
from src.agent import answer_question, build_agent, describe_backend
from src.answer import normalize

# --backend exists because environment variables do not survive closing a
# terminal: a new window silently fell back to the default backend and the run
# died asking for another vendor's key. It no longer has to run before the
# imports -- the provider module reads MODEL_BACKEND when it is asked, not when
# it is loaded -- but it still has to run before the agent is built.
if "--backend" in sys.argv:
    _index = sys.argv.index("--backend")
    if _index + 1 < len(sys.argv):
        os.environ["MODEL_BACKEND"] = sys.argv[_index + 1].lower()

RESULTS_FILE = "data/results.json"
GROUND_TRUTH_FILE = "data/gaia_validation.jsonl"


def load_ground_truth():
    """GAIA's published answers, if the validation file is present.

    Optional by design: without it the runner still works, it just stops
    scoring. The file is not distributed with this repository -- see
    docs/SETUP.md for how to obtain it.
    """
    if not os.path.exists(GROUND_TRUTH_FILE):
        return {}

    truth = {}
    with open(GROUND_TRUTH_FILE, encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("task_id"):
                truth[record["task_id"]] = str(record.get("Final answer", "")).strip()
    return truth


def load_previous():
    """Results from earlier runs, keyed by task_id."""
    if not os.path.exists(RESULTS_FILE):
        return {}
    try:
        with open(RESULTS_FILE, encoding="utf-8") as handle:
            return {r["task_id"]: r for r in json.load(handle)}
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}


def matches(produced, expected):
    """GAIA's exact match, tolerating case and surrounding whitespace."""
    return produced.strip().lower() == expected.strip().lower()


def solve(agent, task):
    """Run one question. Returns (raw, normalized, seconds, error)."""
    started = time.time()
    attachment = None
    if task.get("file_name"):
        attachment = gaia_api.download_file(task["task_id"], task["file_name"])

    try:
        raw = answer_question(agent, task["question"], attachment)
        return raw, normalize(raw), time.time() - started, None
    except Exception as exc:
        traceback.print_exc()
        return "", "", time.time() - started, f"{type(exc).__name__}: {exc}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--pending", action="store_true",
                        help="skip questions already answered correctly")
    parser.add_argument("--backend", type=str, default=None,
                        help="ollama | gemini | groq | anthropic | hf")
    args = parser.parse_args()

    tasks = gaia_api.get_questions()
    if args.task:
        tasks = [t for t in tasks if t["task_id"] == args.task]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    truth = load_ground_truth()
    previous = load_previous()

    # With a limited quota, re-running what already worked wastes requests.
    already_solved = []
    if args.pending:
        pending = []
        for task in tasks:
            earlier = previous.get(task["task_id"])
            if earlier and earlier.get("correct"):
                already_solved.append(earlier)
            else:
                pending.append(task)
        tasks = pending

    # Started before the agent is built, so the instrumentation is in place
    # for the very first model call rather than from the second question on.
    print(f"Tracing: {observability.start_tracing()}")
    print(f"Running {len(tasks)} question(s)  |  {describe_backend()}")
    print(f"Ground truth available for {len(truth)} tasks"
          if truth else "No ground truth file: answers will not be scored")
    if already_solved:
        print(f"Skipped (already correct): {len(already_solved)}")
    print()

    agent = build_agent(verbose=not args.quiet)
    available = getattr(agent.model, "available", None)
    if available:
        print(f"Model pool: {len(available())}\n")

    results = list(already_solved)
    os.makedirs("data", exist_ok=True)

    for index, task in enumerate(tasks, 1):
        print("=" * 70)
        print(f"[{index}/{len(tasks)}] {task['task_id']}  (Level {task.get('Level')})")
        print(task["question"][:300])
        print("-" * 70)

        # Round-robin: spread spend across the pool instead of draining one.
        if hasattr(agent.model, "next_question"):
            agent.model.next_question()

        raw, cleaned, seconds, error = solve(agent, task)

        expected = truth.get(task["task_id"])
        correct = matches(cleaned, expected) if expected is not None else None

        print(f"\n>> RAW        : {raw[-300:]!r}")
        print(f">> NORMALIZED : {cleaned!r}")
        if expected is not None:
            print(f">> EXPECTED   : {expected!r}")
            print(f">> {'*** CORRECT ***' if correct else '--- MISS ---'}")
        print(f">> {seconds:.0f}s" + (f"  ERROR: {error}" if error else ""))
        print()

        results.append({
            "task_id": task["task_id"],
            "level": task.get("Level"),
            "question": task["question"],
            "raw": raw,
            "answer": cleaned,
            "expected": expected,
            "correct": correct,
            "seconds": round(seconds, 1),
            "error": error,
        })

        # Written after EVERY question: a run can be cut short by an exhausted
        # quota or a dropped connection, and finished work should survive it.
        with open(RESULTS_FILE, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)

    empty = sum(1 for r in results if not r["answer"])
    errors = sum(1 for r in results if r["error"])
    total_seconds = sum(r["seconds"] for r in results)
    scored = [r for r in results if r["correct"] is not None]
    hits = sum(1 for r in scored if r["correct"])

    print("=" * 70)
    print(f"{len(results)} questions | {errors} raised | {empty} unanswered | "
          f"{total_seconds / 60:.1f} min total")

    if scored:
        print(f"\nSCORE: {hits}/{len(scored)}  ({100 * hits / len(scored):.0f}%)")
    print(f"Details in {RESULTS_FILE}")

    print("\nAnswers:")
    for record in results:
        mark = "  " if record["correct"] is None else ("OK" if record["correct"] else "XX")
        print(f"  {mark} {record['task_id'][:8]}  {record['answer']!r}")

    # Spans are batched, so the last question can still be in the buffer when
    # the process exits.
    observability.flush()

    missed = [r for r in results if r["correct"] is False]
    if missed:
        print(f"\n{len(missed)} to review:")
        for record in missed:
            print(f"  {record['task_id'][:8]}")
            print(f"      got     : {record['answer']!r}")
            print(f"      expected: {record['expected']!r}")


if __name__ == "__main__":
    main()
