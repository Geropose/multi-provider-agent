"""Regression cases for the answer normalizer.

Every case here came from a real failure. The basic ones encode the formatting
rules GAIA's exact-match grading depends on; the commented ones each cost a
question during a benchmark run before the normalizer learned to handle them.
The comments are the point of this file -- a case without its origin is a
string pair nobody dares delete.

No network, no API key, microseconds.
"""

import pytest

from src.answer import normalize

CASES = [
    # --- Formatting rules the grader depends on ----------------------------
    ("FINAL ANSWER: 42", "42"),
    ("Blah blah.\nFINAL ANSWER: Los Angeles", "Los Angeles"),
    ("The final answer is: **Paris**.", "Paris"),
    ("FINAL ANSWER: 1,234", "1234"),
    ("FINAL ANSWER: $1,500", "1500"),
    ("FINAL ANSWER: 3, 1, 4, 1, 5", "3, 1, 4, 1, 5"),
    ("FINAL ANSWER: cat,dog,  bird", "cat, dog, bird"),
    ('FINAL ANSWER: "White"', "White"),
    ("FINAL ANSWER: 12345.67", "12345.67"),
    ("Long reasoning...\n\nFINAL ANSWER: **Wojciech**", "Wojciech"),
    # One run returned "$89706.00" for an answer of "89706.00": the difference
    # between a point and a zero, and a scored question.
    ("FINAL ANSWER: 89706.00 USD", "89706.00"),
    (None, ""),

    # --- Unexecuted final_answer() calls ------------------------------------
    # Observed during a benchmark run: out of steps with the answer written
    # but never executed. Previously scored as a miss.
    ('Total of 3 studio albums.\n\n```python\nfinal_answer("3")\n```', "3"),
    ("long reasoning\nfinal_answer(42)", "42"),
    ('final_answer("Saint Petersburg")', "Saint Petersburg"),
    ('tried final_answer("wrong") then final_answer("right")', "right"),
    ("FINAL ANSWER: Paris", "Paris"),

    # --- Reasoning left in place of an answer -------------------------------
    # Observed: the agent left its own reasoning as the answer.
    ("Thought: Since we can't use tools to directly extract text from PDFs "
     "or import additional libraries, I will attempt to manually locate the "
     "relevant information by searching within a large portion of the data",
     "unknown"),

    # --- Long values that are nonetheless legitimate ------------------------
    # A long but legitimate list must survive.
    ("FINAL ANSWER: 132, 133, 134, 197, 245", "132, 133, 134, 197, 245"),
    # So must a long single token.
    ("FINAL ANSWER: " + "a" * 130, "a" * 130),

    # Verbatim from a real run: this is the exact string stored in the
    # `answer` field of task bda648d7, where the agent ran out of steps
    # looping over a PDF it could not extract text from and left a fragment
    # of its own reasoning behind. The case above is a trimmed version of
    # this one; this is the untouched original, kept so that any future
    # change to the prose rejection is measured against what the agent
    # actually emitted rather than against a paraphrase.
    ("Thought: Since we can't use tools to directly extract text from "
     "PDFs or import additional libraries, I will attempt to manually "
     "locate the relevant information by searching within a large "
     "portion of the provided binary data content",
     "unknown"),
]


@pytest.mark.parametrize("given,expected", CASES)
def test_normalize(given, expected):
    assert normalize(given) == expected


def test_every_case_is_covered():
    """Guards the count, so a case cannot be dropped in a careless edit."""
    assert len(CASES) == 21
