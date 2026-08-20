"""Agent tools.

Design rule applied throughout: no tool raises. On failure they return a string
starting with ERROR:, so the agent reads it as an observation and changes
approach instead of killing the step.

Error text matters more than it looks -- the agent reads it and acts on it. A
message that only states the technical problem invites improvisation; one run
answered a chess question by looping the same comment hundreds of times after
reading a bare "missing token" error. Messages here say what to do next.
"""

import base64
import difflib
import glob
import os
import re
import subprocess
import sys
import zipfile

from smolagents import tool

# GAIA attachments are named after the task_id: a 36-character UUID. The model
# retypes it wrong often enough to matter, then fails to notice it is reading an
# error message instead of a file and answers 0.00 with full confidence. Before
# giving up on a path, look for the closest filename.
ATTACHMENT_DIRS = ("data/attachments", "downloads", "files")


def _resolve_path(path):
    if os.path.exists(path):
        return path

    candidates = []
    for directory in ATTACHMENT_DIRS:
        candidates.extend(glob.glob(os.path.join(directory, "*")))
    if not candidates:
        return path

    requested = os.path.basename(path)
    names = [os.path.basename(c) for c in candidates]

    close = difflib.get_close_matches(requested, names, n=1, cutoff=0.85)
    if close:
        chosen = candidates[names.index(close[0])]
        print(f"  [path] {requested!r} not found; using closest match: {chosen}")
        return chosen

    return path


# Vision follows the active backend. Left pinned to one provider it would ask
# for a key the user does not have while every other tool works fine.
VISION_BACKEND = os.environ.get("MODEL_BACKEND", "ollama").lower()
VISION_MODELS = {
    "ollama": os.environ.get("OLLAMA_VISION_MODEL", "ollama_chat/qwen2.5vl:7b"),
    "gemini": os.environ.get("GEMINI_MODEL_ID", "gemini/gemini-flash-latest"),
    "anthropic": os.environ.get("ANTHROPIC_MODEL_ID", "anthropic/claude-sonnet-5"),
}
VISION_MAX_TOKENS = 2000


# ---------------------------------------------------------------------------
# Web
# ---------------------------------------------------------------------------

@tool
def web_search(query: str) -> str:
    """Search the web and return titles, URLs and snippets.

    Args:
        query: Search terms. Be specific: proper nouns and years help far more
            than long sentences.
    """
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # package's former name
        except ImportError:
            return "ERROR: search package missing. Install with: pip install ddgs"

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=8))
    except Exception as exc:
        return (f"ERROR: search failed ({exc}). Rephrase the query or try a "
                "different source.")

    if not results:
        return "No results. Try fewer words or synonyms."

    return "\n\n".join(
        f"# {r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}"
        for r in results
    )


# A wiki's sidebar, language list and footer carry no information and are
# replayed on every agent step. Removing them is the largest single lever on
# token usage, but the real gain is reach: on the article used for testing, the
# discography table moved from character ~40,000 to ~21,700, which is the
# difference between falling outside the truncation limit and inside it.
_CHROME = (
    "jump to content", "move to sidebar", "main menu", "personal tools",
    "navigation", "toggle the table of contents", "edit links", "view history",
    "what links here", "related changes", "upload file", "special pages",
    "printable version", "permanent link", "page information", "cite this page",
    "download as pdf", "in other projects", "print/export", "appearance",
    "create account", "log in", "donate", "recent changes", "community portal",
    "learn to edit", "contact us", "about wikipedia", "random article",
)

# Past these headings a page is citation apparatus, not content.
_CUT_AT = ("references\n", "external links\n", "further reading\n",
           "see also\n", "notes\n", "bibliography\n")

# Table-of-contents entries: links pointing at anchors on the same page.
# Without this, searching for a section heading finds its TOC entry instead of
# the actual table -- three wasted steps in one observed run.
_TOC_ANCHOR = re.compile(r"^[*+\-]?\s*\[?[\d.\s]*$|^[^|]{0,60}\]\(#[^)]*\)$")


def _clean_page(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().lstrip("*# ").rstrip("-") in _CHROME:
            continue
        if (stripped.startswith("*") and stripped.count("](") == 1
                and len(stripped) < 200 and "/wiki/" in stripped):
            continue
        if _TOC_ANCHOR.match(stripped):
            continue
        lines.append(stripped)

    cleaned = "\n".join(lines)

    lowered = cleaned.lower()
    for heading in _CUT_AT:
        index = lowered.rfind("\n" + heading)
        if index > len(cleaned) * 0.5:   # only in the second half of the page
            cleaned = cleaned[:index]
            lowered = cleaned.lower()
    return cleaned


@tool
def visit_page(url: str) -> str:
    """Fetch a web page and return its contents as text.

    Args:
        url: Full URL including http:// or https://.
    """
    import requests
    from markdownify import markdownify

    try:
        response = requests.get(url, timeout=40,
                                headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
    except Exception as exc:
        return f"ERROR: could not open {url} ({exc})"

    try:
        text = markdownify(response.text)
    except Exception:
        text = response.text

    # 35k characters: verified against a long Wikipedia article where the table
    # the question needed starts around character 21,700 of the cleaned text.
    # A smaller cap cut it off and produced a wrong answer.
    return _clean_page(text)[:35000]


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _read_tabular(path):
    import pandas as pd

    if path.lower().endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(path, sheet_name=None)   # None reads every sheet
        parts = []
        for name, frame in sheets.items():
            parts.append(f"### Sheet: {name}  "
                         f"({len(frame)} rows x {len(frame.columns)} columns)")
            parts.append(frame.to_csv(index=False))
        return "\n".join(parts)

    separator = "\t" if path.lower().endswith(".tsv") else ","
    frame = pd.read_csv(path, sep=separator)
    return (f"### {len(frame)} rows x {len(frame.columns)} columns\n"
            f"{frame.to_csv(index=False)}")


def _read_pdf(path):
    from pypdf import PdfReader

    reader = PdfReader(path)
    return "\n\n".join(
        f"--- page {i + 1} ---\n{(page.extract_text() or '').strip()}"
        for i, page in enumerate(reader.pages)
    )


def _read_docx(path):
    from docx import Document

    document = Document(path)
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _read_pptx(path):
    from pptx import Presentation

    presentation = Presentation(path)
    parts = []
    for index, slide in enumerate(presentation.slides, 1):
        parts.append(f"--- slide {index} ---")
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                parts.append(shape.text)
    return "\n".join(parts)


def _read_zip(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        target = os.path.splitext(path)[0] + "_extracted"
        archive.extractall(target)
    return f"Extracted to {target}. Contents:\n" + "\n".join(names)


@tool
def read_file(path: str) -> str:
    """Read an attached file and return its contents as text.

    Handles Excel and CSV (all sheets), PDF, Word, PowerPoint, ZIP, and any
    text file (txt, json, xml, py, md). For images use analyze_image; for audio
    use transcribe_audio.

    Args:
        path: Local path to the file, exactly as given in the question.
    """
    path = _resolve_path(path)
    if not os.path.exists(path):
        return f"ERROR: file not found: {path}"

    extension = os.path.splitext(path)[1].lower()
    try:
        if extension in (".xlsx", ".xls", ".csv", ".tsv"):
            return _read_tabular(path)[:60000]
        if extension == ".pdf":
            return _read_pdf(path)[:60000]
        if extension == ".docx":
            return _read_docx(path)[:60000]
        if extension == ".pptx":
            return _read_pptx(path)[:60000]
        if extension == ".zip":
            return _read_zip(path)
        if extension in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
            return "This is an image: use analyze_image instead of read_file."
        if extension in (".mp3", ".wav", ".m4a", ".flac", ".ogg"):
            return "This is audio: use transcribe_audio instead of read_file."
        if extension == ".py":
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                source = handle.read()[:60000]
            return (source + "\n\n--- NOTE ---\nThis is source code. If the "
                    "question asks for its OUTPUT, do not paste it into your "
                    "code block: call run_python_file(path) and read what it "
                    "prints.")

        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()[:60000]
    except Exception as exc:
        return f"ERROR: could not read {path} ({type(exc).__name__}: {exc})"


@tool
def run_python_file(path: str) -> str:
    """Execute a .py file in a real Python process and return what it prints.

    Use this when the question asks for the result or output of an attached
    script. Do not copy the code into the agent's own code block: that sandbox
    is a restricted interpreter that rejects classes with `pass`, deep
    recursion and much else, and you will lose steps fighting it.

    Args:
        path: Local path to the .py file.
    """
    path = _resolve_path(path)
    if not os.path.exists(path):
        return f"ERROR: file not found: {path}"

    absolute = os.path.abspath(path)
    try:
        # Absolute path on purpose: cwd is the script's directory, so a relative
        # path would resolve twice and miss.
        completed = subprocess.run(
            [sys.executable, absolute],
            capture_output=True, text=True, timeout=120,
            cwd=os.path.dirname(absolute) or ".",
        )
    except subprocess.TimeoutExpired:
        return "ERROR: the script ran longer than 120s and was stopped."
    except Exception as exc:
        return f"ERROR: could not run {path} ({type(exc).__name__}: {exc})"

    parts = []
    if completed.stdout.strip():
        parts.append(f"STDOUT:\n{completed.stdout.strip()[-8000:]}")
    if completed.stderr.strip():
        parts.append(f"STDERR:\n{completed.stderr.strip()[-2000:]}")
    parts.append(f"(exit code {completed.returncode})")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Multimodal
# ---------------------------------------------------------------------------

@tool
def analyze_image(path: str, question: str) -> str:
    """Look at an image and answer a specific question about it.

    Args:
        path: Local path to the image file.
        question: What you want to know. Be specific: asking how many red
            apples are visible works far better than asking for a description.
    """
    path = _resolve_path(path)
    if not os.path.exists(path):
        return f"ERROR: file not found: {path}"

    extension = os.path.splitext(path)[1].lower().lstrip(".")
    mime = {"jpg": "jpeg"}.get(extension, extension)

    with open(path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")

    content = [
        {"type": "text", "text": question},
        {"type": "image_url",
         "image_url": {"url": f"data:image/{mime};base64,{encoded}"}},
    ]

    model = VISION_MODELS.get(VISION_BACKEND)
    if not model:
        # Tells the agent what to do, not just what broke.
        return ("ERROR: no vision model is configured for this backend. Do not "
                "retry analyze_image or look for workarounds: you will not be "
                "able to see the image. Answer with your best estimate from the "
                "question text and call final_answer() now.")

    try:
        import litellm
        # No temperature: Claude 5 models reject sampling parameters with a 400,
        # and Gemini does not need them here.
        response = litellm.completion(
            model=model,
            max_tokens=VISION_MAX_TOKENS,
            messages=[{"role": "user", "content": content}],
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"ERROR: image analysis failed ({type(exc).__name__}: {exc})"


@tool
def transcribe_audio(path: str) -> str:
    """Transcribe an audio file to text.

    Args:
        path: Local path to the audio file (mp3, wav, m4a).
    """
    path = _resolve_path(path)
    if not os.path.exists(path):
        return f"ERROR: file not found: {path}"

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return ("ERROR: transcription unavailable. Install it with: "
                "pip install faster-whisper")

    try:
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(path)
        return " ".join(segment.text for segment in segments).strip()
    except Exception as exc:
        return f"ERROR: transcription failed ({type(exc).__name__}: {exc})"


ALL_TOOLS = [web_search, visit_page, read_file, run_python_file,
             analyze_image, transcribe_audio]
