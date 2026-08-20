"""Gradio interface for the HuggingFace Space.

Kept at the repository root because Spaces expects the entry point there. The
heavy lifting lives in src/; this file only wires the UI to it.

Note on backends: a free Space has no GPU, so the local Ollama backend cannot
run here. Set MODEL_BACKEND and the matching API key under
Settings -> Variables and secrets to make the Space functional.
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

from src import gaia_api
from src.agent import answer_question, build_agent, describe_backend
from src.answer import normalize

# A badly formatted answer has some chance of matching; an empty one has none.
FALLBACK = "unknown"


def run_and_submit_all(profile: gr.OAuthProfile | None):
    if not profile:
        return "Sign in with the HuggingFace button above.", None

    username = profile.username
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


with gr.Blocks() as demo:
    gr.Markdown("# GAIA Agent")
    gr.Markdown(
        "Sign in with HuggingFace and press Run. This takes several minutes: "
        "twenty questions, each of which may need web searches and file "
        "parsing. Step-by-step detail goes to the console."
    )
    gr.Markdown(f"`{describe_backend()}`")

    gr.LoginButton()
    run_button = gr.Button("Run evaluation and submit answers", variant="primary")

    status_output = gr.Textbox(label="Result", lines=5, interactive=False)
    results_table = gr.DataFrame(label="Questions and answers", wrap=True)

    run_button.click(fn=run_and_submit_all,
                     outputs=[status_output, results_table])


if __name__ == "__main__":
    print("\n" + "-" * 30 + " starting " + "-" * 30)
    print(describe_backend())
    demo.launch(debug=True, share=False)
