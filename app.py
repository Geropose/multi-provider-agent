"""Gradio interface for the HuggingFace Space.

Kept at the repository root because Spaces expects the entry point there. The
heavy lifting lives in src/; this file only wires the UI to it.

Three tabs, and the split between them is deliberate.

The public tab runs the answer normalizer, which is pure string processing: no
model, no key, no network, no cost, and nothing a visitor can exhaust. It is
also the part worth showing. GAIA is graded by exact string match, so the
distance between a correct answer and a zero is a layer of formatting rules,
and that layer is where the reported score actually comes from.

The full evaluation is restricted to the Space owner. It runs twenty questions
against a live provider and submits them to the course grader under the
signed-in account -- spending whichever API key sits in this Space's secrets,
which is not the visitor's. An open button there would be a stranger spending
someone else's quota to submit answers in their own name.

A demo of the agent itself would need cached traces, and those traces would
carry GAIA questions and their answers. GAIA is a gated dataset: redistributing
it would let anyone score without solving anything, which is why data/ is
excluded from this repository. So the agent is not replayed here --
docs/RESULTS.md reports what it did instead.

Note on backends: a free Space has no GPU, so the local Ollama backend cannot
run here. Set MODEL_BACKEND and the matching API key under
Settings -> Variables and secrets to make the full evaluation work.
"""

import os
import sys
import traceback

# Windows and container consoles vary in default encoding; forcing UTF-8 avoids
# a UnicodeEncodeError killing a run over a single accented character.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import gradio as gr
import pandas as pd

# .env is read here rather than in a library module: an import with a side
# effect on the environment is the kind of thing that works until two entry
# points disagree about the order they run in. Values already exported win.
try:
    from dotenv import load_dotenv

    load_dotenv(override=False)
except ImportError:
    pass

from src.answer import normalize

# A badly formatted answer has some chance of matching; an empty one has none.
FALLBACK = "unknown"

# Set this in the Space's Variables so the full evaluation stays with its owner.
# Unset means unrestricted, which is the right default for a local run.
SPACE_OWNER = os.environ.get("SPACE_OWNER", "").strip().lower()

# Gradio's login button pulls in OAuth, and outside a Space that fails unless the
# machine happens to be logged in to HuggingFace -- so a reviewer who clones this
# and runs `python app.py` gets an HF credentials error instead of a page. The
# two public tabs need no identity at all, so the button is only built where it
# can work. Locally, the way to run the agent is scripts/run_local.py.
IN_SPACE = bool(os.environ.get("SPACE_ID"))

# The only free Space hardware is ZeroGPU, and ZeroGPU refuses to start an app
# that defines no @spaces.GPU function ("No @spaces.GPU function detected
# during startup"). Nothing here needs a GPU -- every model is a remote API --
# so this function exists only to satisfy that startup check and is never
# called. The `spaces` package is only present inside a Space; elsewhere this
# is skipped.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_startup_check():
        return None
except ImportError:
    pass

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "docs", "RESULTS.md")


# ---------------------------------------------------------------------------
# Public tab: the deterministic layer
# ---------------------------------------------------------------------------

# Every one of these is a failure mode observed during a real run, not an
# illustration. The regression suite in tests/test_answer.py pins all of them.
EXAMPLES = [
    ("A tool call left in the output",
     'Total of 3 studio albums.\n\n```python\nfinal_answer("3")\n```'),
    ("Currency symbols and thousands separators",
     "FINAL ANSWER: $1,234.50"),
    ("Two calls, where the last one wins",
     'tried final_answer("wrong") then final_answer("right")'),
    ("Reasoning left where an answer belonged",
     "Thought: Since we can't use tools to directly extract text from PDFs or "
     "import additional libraries, I will attempt to manually locate the "
     "relevant information by searching within a large portion of the provided "
     "binary data content"),
    ("A long list, which must survive intact",
     "FINAL ANSWER: 132, 133, 134, 197, 245"),
]


def normalise_text(raw: str):
    """Show what the grader would receive, beside what the model produced."""
    if not raw or not raw.strip():
        return "", "Paste some model output above."

    result = normalize(raw)
    verdict = (f"Submitted to the grader as: {result!r}\n\n"
               f"{len(raw)} characters in, {len(result)} out.")
    if result == FALLBACK:
        verdict += (
            f"\n\nThis output was rejected as reasoning rather than an answer, "
            f"so {FALLBACK!r} is submitted instead. A wrong answer scores the "
            f"same as an empty one, and an empty one cannot even be counted as "
            f"attempted.")
    return result, verdict


# ---------------------------------------------------------------------------
# Owner-only tab: the real run
# ---------------------------------------------------------------------------

def run_and_submit_all(profile: gr.OAuthProfile | None):
    if not profile:
        return "Sign in with the HuggingFace button above.", None

    username = profile.username
    if SPACE_OWNER and username.lower() != SPACE_OWNER:
        return (
            "The full evaluation is restricted to the owner of this Space.\n\n"
            "It runs twenty questions against a live provider and submits them "
            "to the course grader in your name, spending the API key stored in "
            "this Space's secrets. Neither of those is a stranger's to spend.\n\n"
            "The normalizer tab runs for everyone, and the results tab reports "
            "what the agent scored. To run the agent yourself, clone the "
            "repository and supply your own key: docs/SETUP.md has the steps."
        ), None

    # Imported here rather than at module level: these pull smolagents and the
    # whole tool chain, and the two public tabs have to load even where that
    # import fails.
    from src import gaia_api
    from src.agent import answer_question, build_agent

    space_id = os.getenv("SPACE_ID", "local")
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"

    try:
        tasks = gaia_api.get_questions()
    except Exception as exc:
        return f"Could not fetch questions: {exc}", None
    if not tasks:
        return "The API returned an empty question list.", None

    try:
        agent = build_agent(verbose=True)
    except Exception as exc:
        return f"Could not build the agent: {exc}", None

    answers, log = [], []
    for index, task in enumerate(tasks, 1):
        task_id = task.get("task_id")
        question = task.get("question")
        if not task_id or question is None:
            continue

        print(f"\n=== [{index}/{len(tasks)}] {task_id} ===")

        attachment = None
        if task.get("file_name"):
            try:
                attachment = gaia_api.download_file(task_id, task["file_name"])
            except Exception as exc:
                print(f"  [file] download failed: {exc}")

        # Per-question isolation: one failure must not cost the whole run.
        try:
            raw = answer_question(agent, question, attachment)
            final = normalize(raw)
        except Exception:
            traceback.print_exc()
            final = ""

        final = final or FALLBACK
        print(f"  -> {final!r}")

        answers.append({"task_id": task_id, "submitted_answer": final})
        log.append({"Task ID": task_id, "Question": question[:200],
                    "Answer": final})

    if not answers:
        return "The agent produced no answers.", pd.DataFrame(log)

    try:
        outcome = gaia_api.submit(username, agent_code, answers)
    except Exception as exc:
        return f"Submission failed: {exc}", pd.DataFrame(log)

    status = (
        "Submitted.\n"
        f"User: {outcome.get('username')}\n"
        f"Score: {outcome.get('score', 'N/A')}% "
        f"({outcome.get('correct_count', '?')}/"
        f"{outcome.get('total_attempted', '?')} correct)\n"
        f"Message: {outcome.get('message', '')}"
    )
    return status, pd.DataFrame(log)


# ---------------------------------------------------------------------------
# Results tab
# ---------------------------------------------------------------------------

def load_results() -> str:
    try:
        with open(RESULTS_PATH, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        return (f"`docs/RESULTS.md` could not be read here ({exc}). "
                "It is in the repository.")


def describe_backend_safely() -> str:
    """The backend line, without letting one bad import take down the page."""
    try:
        from src.agent import describe_backend
        return describe_backend()
    except Exception as exc:
        return f"backend unavailable in this environment ({exc})"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="multi-provider-agent") as demo:
    gr.Markdown("# multi-provider-agent")
    gr.Markdown(
        "A GAIA benchmark agent that keeps working when the LLM provider does "
        "not. It scores **12/20** on the evaluation set used by the "
        "HuggingFace Agents Course, and the local scoring harness predicted "
        "that number exactly.\n\n"
        "Source, architecture notes and results: "
        "[github.com/Geropose/multi-provider-agent]"
        "(https://github.com/Geropose/multi-provider-agent)"
    )

    with gr.Tab("Answer normalizer"):
        gr.Markdown(
            "GAIA is graded by exact string match: one extra word scores zero. "
            "Between the model's output and the grader sits a deterministic "
            "layer that strips tool calls, preambles, currency symbols and "
            "thousands separators, and rejects prose that is reasoning rather "
            "than an answer.\n\n"
            "It runs here in full. No model, no API key, no network — which is "
            "also why this is the part that can be handed to anyone."
        )
        raw_input = gr.Textbox(
            label="Raw model output", lines=6,
            placeholder="Paste anything a model might return...")
        with gr.Row():
            normalise_button = gr.Button("Normalize", variant="primary")
            clear_button = gr.ClearButton(components=[raw_input])
        normalised = gr.Textbox(label="Normalized answer", interactive=False)
        explanation = gr.Textbox(label="What happened", lines=5,
                                 interactive=False)

        gr.Examples(
            examples=[[text] for _, text in EXAMPLES],
            example_labels=[label for label, _ in EXAMPLES],
            inputs=[raw_input],
            label="Cases observed during the benchmark run, each pinned by a test",
        )

        normalise_button.click(fn=normalise_text, inputs=[raw_input],
                               outputs=[normalised, explanation])
        clear_button.add([normalised, explanation])

    with gr.Tab("Results"):
        gr.Markdown(load_results())

    with gr.Tab("Full evaluation"):
        gr.Markdown(
            "Runs all twenty questions against a live provider and submits "
            "them to the course grader. Restricted to the owner of this Space: "
            "it spends the API quota held in this Space's secrets and submits "
            "under the signed-in account.\n\n"
            "To run it yourself, clone the repository and bring your own key. "
            "`docs/SETUP.md` has the steps."
        )
        gr.Markdown(f"`{describe_backend_safely()}`")

        if IN_SPACE:
            gr.LoginButton()
            run_button = gr.Button("Run evaluation and submit answers",
                                   variant="primary")

            status_output = gr.Textbox(label="Result", lines=6,
                                       interactive=False)
            results_table = gr.DataFrame(label="Questions and answers",
                                         wrap=True)

            run_button.click(fn=run_and_submit_all,
                             outputs=[status_output, results_table])
        else:
            gr.Markdown(
                "*Not running inside a Space, so there is no HuggingFace "
                "identity to sign in with and this tab is inert. Run "
                "`python scripts/run_local.py --backend <name>` instead: it "
                "scores locally against GAIA's published answers and spends no "
                "submission.*"
            )


if __name__ == "__main__":
    print("\n" + "-" * 30 + " starting " + "-" * 30)
    print(describe_backend_safely())
    demo.launch(debug=True, share=False)
