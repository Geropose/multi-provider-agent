"""Client for the course scoring API.

The only module that talks to the grading server. Everything else works with
data already in memory or on disk, so when the API misbehaves -- and it did --
there is one file to look at.
"""

import os
import re

import requests

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
DOWNLOAD_DIR = "downloads"

# The API currently answers 404 on /files/{task_id} ("No file path associated
# with task_id") for every question that has an attachment. Since GAIA
# attachments are public benchmark fixtures, a local copy is used as a fallback
# rather than losing a quarter of the benchmark to someone else's outage.
LOCAL_FILES_DIR = os.environ.get("GAIA_LOCAL_FILES", "data/attachments")

# Signatures for the formats GAIA uses, for when the API names nothing.
MAGIC_BYTES = [
    (b"%PDF", ".pdf"),
    (b"\x89PNG", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"ID3", ".mp3"),
    (b"\xff\xfb", ".mp3"),
    (b"RIFF", ".wav"),
    (b"\x1f\x8b", ".gz"),
]


def get_questions(api_url=DEFAULT_API_URL):
    """Return the task list: [{task_id, question, file_name?}, ...]."""
    response = requests.get(f"{api_url}/questions", timeout=30)
    response.raise_for_status()
    return response.json()


def _guess_extension(response, declared_name):
    """Infer the real file type, in descending order of reliability."""
    if declared_name and "." in declared_name:
        return os.path.splitext(declared_name)[1]

    disposition = response.headers.get("content-disposition", "")
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition)
    if match and "." in match.group(1):
        return os.path.splitext(match.group(1).strip())[1]

    for signature, extension in MAGIC_BYTES:
        if response.content.startswith(signature):
            return extension

    # Office formats are all ZIP archives, so telling them apart means looking
    # at the entry names inside.
    if response.content.startswith(b"PK"):
        head = response.content[:4000]
        if b"xl/" in head:
            return ".xlsx"
        if b"word/" in head:
            return ".docx"
        if b"ppt/" in head:
            return ".pptx"
        return ".zip"

    return ".txt"


def _find_local(task_id):
    if not os.path.isdir(LOCAL_FILES_DIR):
        return None
    for name in os.listdir(LOCAL_FILES_DIR):
        if name.startswith(task_id):
            return os.path.join(LOCAL_FILES_DIR, name)
    return None


def download_file(task_id, declared_name="", api_url=DEFAULT_API_URL):
    """Obtain a task's attachment. Returns a local path, or None.

    Tries the API first, then the local fixtures directory (configurable via
    the GAIA_LOCAL_FILES environment variable), and reports which path it took.
    """
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    try:
        response = requests.get(f"{api_url}/files/{task_id}", timeout=60)
        if response.ok and response.content:
            extension = _guess_extension(response, declared_name)
            path = os.path.join(DOWNLOAD_DIR, f"{task_id}{extension}")
            with open(path, "wb") as handle:
                handle.write(response.content)
            print(f"  [file] API -> {path} ({len(response.content)} bytes)")
            return path
        reason = f"HTTP {response.status_code}"
    except requests.RequestException as exc:
        reason = f"network: {exc}"

    local = _find_local(task_id)
    if local:
        print(f"  [file] local -> {local}  (API returned {reason})")
        return local

    print(f"  [file] NO ATTACHMENT for {task_id} (API returned {reason}, "
          f"and nothing matching in {LOCAL_FILES_DIR}/)")
    return None


def submit(username, agent_code, answers, api_url=DEFAULT_API_URL):
    """Submit answers. `answers` is [{task_id, submitted_answer}, ...]."""
    payload = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers,
    }
    response = requests.post(f"{api_url}/submit", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()
