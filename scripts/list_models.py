"""List the models your key can actually reach, by asking the provider.

Model IDs get retired and renamed, and the 404 only shows up once a run is
already under way. This asks instead of guessing.

    python scripts/list_models.py            # the active backend
    python scripts/list_models.py groq       # a specific one
    python scripts/list_models.py all        # every provider with a key set
"""

import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# .env is read here rather than in a library module: an import with a side
# effect on the environment is the kind of thing that works until two entry
# points disagree about the order they run in. Values already exported win.
try:
    from dotenv import load_dotenv

    load_dotenv(override=False)
except ImportError:
    pass

# Groq is OpenAI-compatible, so it shares a response shape with most vendors;
# Gemini uses its own.
PROVIDERS = {
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/models",
        "key": "GEMINI_API_KEY",
        "prefix": "gemini/",
        "where": "https://aistudio.google.com/apikey",
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1/models",
        "key": "GROQ_API_KEY",
        "prefix": "groq/",
        "where": "https://console.groq.com/keys",
    },
}

# Models that exist but are useless for a text agent.
SKIP = ("whisper", "tts", "embedding", "guard", "image", "moderation",
        "lyria", "robotics", "computer-use", "veo", "imagen", "orpheus")


def fetch(config, key):
    if config["prefix"] == "gemini/":
        response = requests.get(config["url"], params={"key": key}, timeout=30)
    else:
        response = requests.get(config["url"],
                                headers={"Authorization": f"Bearer {key}"},
                                timeout=30)
    response.raise_for_status()
    return response.json()


def extract(payload):
    """Normalize the two response shapes into [(id, detail)]."""
    if "models" in payload:                       # Gemini
        return [(m["name"].replace("models/", ""), m.get("displayName", ""))
                for m in payload["models"]
                if "generateContent" in m.get("supportedGenerationMethods", [])]
    return [(m["id"], m.get("owned_by", "")) for m in payload.get("data", [])]


def show(name):
    config = PROVIDERS[name]
    key = os.environ.get(config["key"])
    if not key:
        print(f"\n### {name}: {config['key']} not set")
        print(f"    Get one at {config['where']}")
        return

    try:
        payload = fetch(config, key)
    except Exception as exc:
        print(f"\n### {name}: could not read the catalogue ({exc})")
        return

    usable = [(i, d) for i, d in extract(payload)
              if not any(s in i.lower() for s in SKIP)]

    print(f"\n### {name}: {len(usable)} text models available\n")
    for model_id, detail in sorted(usable):
        print(f'    "{config["prefix"]}{model_id}",    # {detail}')


def main():
    requested = (sys.argv[1] if len(sys.argv) > 1
                 else os.environ.get("MODEL_BACKEND", "gemini")).lower()
    targets = list(PROVIDERS) if requested == "all" else [requested]

    unknown = [t for t in targets if t not in PROVIDERS]
    if unknown:
        print(f"No catalogue endpoint for: {unknown}. "
              f"Options: {list(PROVIDERS)} or 'all'")
        sys.exit(1)

    for name in targets:
        show(name)

    print("\n" + "=" * 60)
    print("Paste the ones you want into the matching pool in src/providers.py,")
    print("then verify which ones actually answer:")
    print("    python scripts/check_models.py")


if __name__ == "__main__":
    main()
