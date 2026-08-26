"""Final-answer normalization for GAIA's exact-match grading.

Two layers work together. The system prompt asks the model to end with a
final_answer() call; this module extracts that value and strips everything that
breaks a string comparison.

Both are needed. A model under pressure ignores the formatting rule -- one run
returned "$89706.00" for a question whose answer was "89706.00", which is the
difference between a point and a zero. The instruction reduces how often that
happens; this layer removes it.

Deterministic on purpose: no tokens, no network, microseconds, and testable
without an API key. The regression cases live in tests/test_answer.py; each one
came from a run this module got wrong.
"""

import re

# Anchored to line start. Without that it matches the "final answer is" inside
# any prose sentence and swallows the answer that follows.
MARKER = re.compile(r"^[ \t]*FINAL ANSWER[ \t]*:?[ \t]*",
                    re.IGNORECASE | re.MULTILINE)

# When the agent runs out of steps, smolagents returns the model's last text
# instead of an answer -- and that text usually contains the call it never got
# to execute: final_answer("3"). The value was there, lost by one step.
CALL = re.compile(r"""final_answer\s*\(\s*(?:["']([^"']*)["']|([^)]*?))\s*\)""",
                  re.IGNORECASE)

PREAMBLES = re.compile(
    r"^(the (final )?answer is|answer|result|la respuesta es)\b\s*[:\-]?\s*",
    re.IGNORECASE,
)

CURRENCY = re.compile(r"^[$€£¥]\s*|\s*(usd|dollars?|euros?)$", re.IGNORECASE)

# A number carrying thousands separators: 1,234 / 12,345.67 / 1 234
THOUSANDS = re.compile(r"^-?\d{1,3}([,\s]\d{3})+(\.\d+)?$")

# No GAIA answer is a paragraph. If one survives cleaning, the agent did not
# answer -- it left its own reasoning behind. Sending that cannot score.
MAX_LENGTH = 120
REASONING_TRACES = ("thought:", "thoughts:", "let's ", "i will ", "i need to ",
                    "since we ", "however,")


def _strip_decorations(token):
    token = token.replace("**", "").replace("`", "").strip()
    token = token.strip('"').strip("'").strip()
    token = re.sub(r"\.$", "", token).strip()
    return token.strip('"').strip("'").strip()


def _clean_item(item):
    item = _strip_decorations(item)
    item = CURRENCY.sub("", item).strip()
    if THOUSANDS.match(item):
        return item.replace(",", "").replace(" ", "")
    return item


def _reject_prose(text, fallback="unknown"):
    if len(text) <= MAX_LENGTH:
        return text
    lowered = text.lower()
    if any(trace in lowered for trace in REASONING_TRACES) or text.count(" ") > 20:
        return fallback
    return text


def normalize(raw):
    """Turn raw agent output into the bare value that gets submitted."""
    if raw is None:
        return ""

    text = str(raw).strip()

    # An unexecuted final_answer() call is the most explicit signal available,
    # so it is checked before anything else.
    calls = CALL.findall(text)
    if calls:
        last = calls[-1]
        candidate = (last[0] or last[1]).strip()
        if candidate:
            text = candidate
    elif MARKER.search(text):
        text = MARKER.split(text)[-1]

    # First non-empty line: the answer is never a paragraph.
    for line in text.splitlines():
        if line.strip():
            text = line.strip()
            break

    text = PREAMBLES.sub("", text).strip()
    text = _strip_decorations(text)
    # Currency is stripped before the list split, or "$1,500" becomes two items.
    text = CURRENCY.sub("", text).strip()

    if "," in text and not THOUSANDS.match(text):
        items = [_clean_item(part) for part in text.split(",")]
        if all(items):
            return _reject_prose(", ".join(items))

    return _reject_prose(_clean_item(text))
