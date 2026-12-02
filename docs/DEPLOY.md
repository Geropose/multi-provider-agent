# Deploying to a HuggingFace Space

`app.py` runs anywhere, but the full evaluation tab needs a Space: it signs in
through HuggingFace OAuth, which only exists there. The two public tabs — the
answer normalizer and the results — work locally with `python app.py`.

## What the Space exposes, and what it does not

| Tab | Who can use it | Cost per visitor |
|---|---|---|
| Answer normalizer | Anyone | None. Pure string processing, no model and no network |
| Results | Anyone | None. Renders `docs/RESULTS.md` |
| Full evaluation | The Space owner only | Twenty questions against a live provider |

The gate on the third tab is not decoration. That button runs the agent on the
API key held in the Space's secrets and submits the answers to the course grader
under the signed-in account. Left open, a stranger spends someone else's quota
to submit results in their own name.

The agent itself is not replayed in the Space. Doing that would mean shipping
cached traces, and the traces carry GAIA questions together with their answers.
GAIA is gated: redistributing it would let anyone score without solving
anything. That is the same reason `data/` is excluded from this repository.

## The README problem, and why there is a `space` branch

A Space reads its configuration from YAML front matter at the top of its
`README.md`. This repository's `README.md` has a different job, and a YAML block
above it renders as clutter on GitHub.

So the Space is fed from a `space` branch whose only difference from `main` is
that `README.md` is replaced with the Space's configuration file. Nothing else
diverges, and the branch is re-synced by merging `main` into it.

## One-time setup

**1. Create the Space.** At <https://huggingface.co/new-space>:

| Field | Value |
|---|---|
| Owner | your HuggingFace username (not necessarily your GitHub one) |
| Space name | `multi-provider-agent` |
| License | MIT |
| SDK | **Gradio** |
| Hardware | the free tier on offer — see the note below |
| Visibility | Public |

**2. Set the variables.** In the Space, *Settings → Variables and secrets*:

| Kind | Name | Value |
|---|---|---|
| Variable | `SPACE_OWNER` | your **HuggingFace** username, exactly as it appears in the Space URL |
| Variable | `MODEL_BACKEND` | `gemini` |
| Secret | `GEMINI_API_KEY` | your key |

`SPACE_OWNER` is what restricts the full evaluation. Leave it unset and the tab
is open to anyone who signs in.

`SPACE_OWNER` is compared case-insensitively against the signed-in username, so
it has to be the HuggingFace account that owns the Space. A GitHub username that
happens to differ will silently match nobody, which locks the tab for everyone
including you.

Only one provider key is needed. Whatever the free hardware is, it will not host
a 32B model, so the `ollama` backend cannot run in a Space; any of `gemini`,
`groq`, `anthropic` or `hf` works, and the failure classification is identical
across all of them.

**On hardware.** HuggingFace's free tier has changed more than once, and at the
time of writing the free option is ZeroGPU rather than a CPU instance;
switching a Space to `cpu-basic` returns `402 Payment Required` without a PRO
subscription. ZeroGPU allocates a GPU only inside functions marked with
`@spaces.GPU`, but it refuses to start an app that defines none: the Space
fails with `No @spaces.GPU function detected during startup`. `app.py`
therefore defines one no-op function under that decorator, which is never
called. Everything else runs on the CPU allocation, exactly as it would on a
CPU instance.

**3. Create the `space` branch.**

```bash
git checkout -b space
```

Replace `README.md` with the Space configuration — the whole file, front matter
included:

```markdown
---
title: Multi Provider Agent
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.24.0
python_version: "3.12"
app_file: app.py
hf_oauth: true
pinned: false
license: mit
---

A GAIA benchmark agent that keeps working when the LLM provider does not.
Source, architecture notes and results: https://github.com/Geropose/multi-provider-agent
```

`hf_oauth: true` is what makes the login button work; without it the owner
cannot sign in and the full evaluation is unreachable for everyone.
`sdk_version` and `python_version` match `requirements.txt`, so the Space does
not install one Gradio and then replace it with another.

Commit it:

```bash
git add README.md
git commit -m "chore: Space configuration for the space branch"
git checkout main
```

**4. Upload the branch.** A Space created through the web form already has a
commit of its own, so `git push` to it is rejected as non-fast-forward unless
forced. Uploading a clean export of the branch avoids that, and `git archive`
includes only tracked files, so the git-ignored `data/` can never reach the
Space:

```bash
hf auth login
mkdir ../space-export
git archive space | tar -x -C ../space-export
hf upload <your-username>/multi-provider-agent ../space-export . --repo-type space --commit-message "Deploy space branch"
```

## Re-syncing after a change to `main`

```bash
git checkout space
git merge main -m "chore: sync space branch with main"
git checkout --ours README.md
git add README.md
git commit --no-edit
git checkout main
```

Then repeat step 4 into an empty export directory. A file deleted on `main`
stays in the Space until it is removed there too: `hf upload` adds and
replaces, it does not delete.

`--ours` keeps the Space's `README.md` and discards the GitHub one, which is the
only file the two branches are meant to disagree about.

## Verifying the deployment

The Space builds in two to three minutes. Check, in order:

1. **The page loads and shows three tabs.** If it does not, the build log is
   under *Logs* in the Space.
2. **The normalizer works.** Paste one of the built-in examples and press
   Normalize. This needs no key, so it working proves the app started; it
   failing points at the build, not at the configuration.
3. **The backend line under the third tab** names the provider you configured.
   If it reads `backend unavailable in this environment`, `MODEL_BACKEND` is
   missing or misspelled.
4. **Sign out, or open the Space in a private window, and press Run.** You
   should get the restriction message rather than a run starting. If a run
   starts, `SPACE_OWNER` is not set.

## Known limits

- **The free tier sleeps.** After a period without traffic the Space suspends
  and the next visitor waits for a cold start. That is acceptable for a
  portfolio link and not for anything else.
- **`faster-whisper` downloads a model on first use.** The audio tool is only
  reachable from the full evaluation, so a visitor never triggers it, but the
  first owner run in a fresh Space pays for the download.
- **The full evaluation takes several minutes** and its step-by-step detail
  goes to the Space logs, not to the page.
