# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Product monitoring, developed here and delivered as its own branches inside Aeyron's
`unified-vision-ai` repo. **There is no application code yet**: no build, lint, test or run
command exists. When the first code lands, add the real commands and the architecture here.

`unified-vision-ai` is a live application (`restaurant-ai`: DeepStream people analytics on a
Jetson Orin NX, in Docker). Its code is on the org branch `ai-first-version`, not in this repo.

## Where documents live

Pick by who reads it, not by topic.

| Home | Who reads it | Tracked? |
|---|---|---|
| `docs/` | whoever runs the app: install, configure, operate. Goes to the org | yes |
| `devdocs/` | the owner only: short, plain development docs. Never goes to the org | yes |
| `.claude/` | agents, skills, plans. Never goes to the org | yes |
| `claudeWorkingDocs/` | Claude: reports, long drafts, scratch, anything over ~1,500 words | no, gitignored |

Nothing tracked may depend on a file in `claudeWorkingDocs/`; a fresh clone lacks it.

## How to write here

- One document per unit of work, at most 200 lines. Tables over prose.
- Never cite a bare identifier. Plain words first, then the reference.
- State what is decided; the reasoning goes in `claudeWorkingDocs/`.
- A blocker is a question with options, a recommendation and the command that resumes.
- Comments, in every file that ships: rare, one line, say what, never why. No header blocks.
  A file that runs on its own gets its run command as its first comment.

## Git

**Remotes: personal plus org.**

| Remote | Repo | Gets | How |
|---|---|---|---|
| `origin` (personal) | `saad-jameel/product_monitoring` | everything tracked | `git push origin <branch>` |
| `aeyron` (org) | `aeyron-tech/unified-vision-ai` | code, setup, `README.md`, `docs/` | `git org` only |

| Local branch | Org branch | How it changes |
|---|---|---|
| `main` | `product-monitoring/main` | first push with `git org main`, then only by pull request |
| `feat/<name>` | `product-monitoring/feat/<name>` | `git org`, then a pull request into `product-monitoring/main` |

- **Never touch any other org branch.** They belong to the running application.
- **Never open a pull request from `product-monitoring/*` into `ai-first-version`.** These
  branches hold only this project's files and start from their own root commit.
- Never bypass the `pre-push` hook with `--no-verify`.
- `git org` and the hook live in `.git/`, so a fresh clone lacks them. Reinstall from the
  `local-repo-workflow-setup` skill, then restore the `product-monitoring/` branch rules above.
- `git org --check` runs only when the owner asks. Its `CHECK_CMD` is empty until there is an app.
- Branch per unit of work. Never commit to `main`, push or merge unasked.
- Commit message: one line, `area: what changed`, at most 72 characters. No type prefix, body or trailers.

**Adding a code folder or setup file** takes two edits in the same change: un-ignore it in
`.gitignore` (an allowlist: `*` first, so new files are invisible to git), and add it to `PATHS`
in `.git/push_org.sh`, or the org never receives it.
