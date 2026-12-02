"""Agent construction and prompt assembly.

A smolagents CodeAgent: instead of emitting JSON tool calls, the model writes
Python that calls the tools as functions, and that code runs in a restricted
interpreter. It buys a lot -- filtering, summing and sorting happen in the same
step as the lookup -- at the cost of two constraints worth knowing, both
documented against default_max_steps() and AUTHORIZED_IMPORTS below.
"""

import os

from smolagents import CodeAgent
from smolagents.monitoring import LogLevel

from src.providers import active_backend, active_model_id, build_model
from src.tools import ALL_TOOLS

# Every step is one request, and on a free tier requests are the scarce
# resource. Measured over a full benchmark run: every correct answer arrived
# within three steps. Steps four onward only re-confirmed what was already
# known, so the ceiling is set where the returns stop.
_DEFAULT_STEPS = {"hf": "8", "anthropic": "12"}


def default_max_steps() -> int:
    return int(os.environ.get("MAX_STEPS",
                              _DEFAULT_STEPS.get(active_backend(), "6")))

# The CodeAgent sandbox is an allowlist, not real Python. "io" is here because
# the model reaches for `from io import StringIO` to parse CSV in memory, and
# without it burns two or three steps retrying variants of the same import.
# Each entry earned its place by being attempted.
AUTHORIZED_IMPORTS = [
    "pandas", "numpy", "math", "statistics", "json", "re", "csv", "io",
    "datetime", "itertools", "collections", "unicodedata", "os",
    "decimal", "fractions", "string", "textwrap",
]

# Formatting rules come from the GAIA paper. The final_answer() call is the
# contract with answer.normalize(): the agent is told to end with it, and the
# normalizer knows how to recover the value even when the run ends before the
# call executes.
INSTRUCTIONS = """You answer questions from the GAIA benchmark.

Grading is exact string match. A correct answer with one extra word scores
zero. Work the problem with the tools you have, and when you have the value,
finish by calling:

    final_answer("<answer>")

Do not write the answer as loose text: without that call the run does not
terminate and you lose a step.

Rules for <answer>:
- A number, or a string of as few words as possible, or a comma-separated list
  of numbers and/or strings. Nothing else: no prose, no units, no explanation,
  no trailing punctuation.
- Numbers: no thousands separators and no units ($, USD, %, kg) unless the
  question explicitly asks for them.
- Strings: no articles, no abbreviations, digits spelled out only if asked.
- Lists: apply the rules above per element, separated by comma and space.

How to work:
- One tool call per code block, then look at the result. Do not chain five
  searches at once: every output is replayed in all following steps, and two
  such blocks exhaust the context before you reach an answer.
- Call final_answer() in the same block where you obtain the value. Do not keep
  confirming what you already confirmed.
- Verify before answering. After a search, open the source with visit_page
  rather than trusting the snippet.
- Do calculations and counts by running Python, never mentally.
- If the attachment is a .py file and the question asks for its output, use
  run_python_file. Your code block runs in a restricted interpreter that does
  not support all of Python (a class with `pass` fails), so pasting the script
  there will cost you steps.
- If a tool returns something starting with ERROR:, do not retry it unchanged:
  change the query, the source, or the approach.
- If you are still unsure after investigating, give your best estimate anyway.
  A well-formatted answer can be right; an empty one never is.
"""

# File types whose contents are inlined into the prompt instead of passed as a
# path. GAIA attachments are named after the task_id -- a 36-character UUID --
# and the model mistypes it, then reads the resulting error message as if it
# were data and answers with confidence. Inlining removes the path from the
# problem and shows real column names from step zero.
INLINE_EXTENSIONS = (".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl",
                     ".txt", ".xml")
# Inlined content is replayed on every step, so past this size the path is
# cheaper than the tokens.
MAX_INLINE_CHARS = 30000


def describe_backend() -> str:
    return (f"backend={active_backend()}  model={active_model_id()}  "
            f"max_steps={default_max_steps()}")


def build_agent(max_steps: int = None, verbose: bool = True) -> CodeAgent:
    """Build the agent once and reuse it across questions."""
    return CodeAgent(
        tools=ALL_TOOLS,
        model=build_model(),
        max_steps=max_steps or default_max_steps(),
        additional_authorized_imports=AUTHORIZED_IMPORTS,
        verbosity_level=LogLevel.INFO if verbose else LogLevel.ERROR,
    )


def build_prompt(question: str, file_path: str | None = None) -> str:
    """Combine formatting rules, the question, and any attachment."""
    parts = [INSTRUCTIONS, "", "QUESTION:", question]

    if file_path:
        extension = os.path.splitext(file_path)[1].lower()
        contents = None

        if extension in INLINE_EXTENSIONS:
            from src.tools import read_file
            loaded = read_file(file_path)
            if not loaded.startswith("ERROR:") and len(loaded) <= MAX_INLINE_CHARS:
                contents = loaded

        if contents is not None:
            parts += ["", "ATTACHED FILE CONTENTS:", contents, "",
                      "The data above is complete: work with it directly, "
                      "there is no need to open the file."]
        else:
            parts += ["", f"This question has an attachment at: {file_path}",
                      "Pass that path exactly as written, do not retype it."]

    return "\n".join(parts)


def answer_question(agent: CodeAgent, question: str,
                    file_path: str | None = None) -> str:
    """Run the agent on one question and return its RAW output.

    Normalization lives in answer.normalize() and is applied outside, on
    purpose: keeping both lets the runner log them side by side, which is what
    separates a reasoning failure from a formatting failure. They are fixed in
    completely different places.
    """
    return str(agent.run(build_prompt(question, file_path)))
