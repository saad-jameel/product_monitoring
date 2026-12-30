# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Product monitoring, developed here and delivered as its own branches inside Aeyron's
`unified-vision-ai` repo. It counts products on a conveyor belt in a recorded video.

`unified-vision-ai` is a live application (`restaurant-ai`: DeepStream people analytics on a
Jetson Orin NX, in Docker). Its code is on the org branch `ai-first-version`, not in this repo.

## Running

From the repo root, inside a venv with `requirements.txt` installed. Options are in `README.md`.

```bash
python src/count_bags.py --video <file>
python -m pytest -q tests
python -m pytest -q tests/test_counting.py::test_counts_once_in_arrow_direction
```

Tests use a fake detector, so they need no weights, GPU or screen.

## How it works

`count_bags.py` runs each frame through crop to zone → detect → clean → track → smooth → count → draw. `run()` takes the detector
as a function, so another model can replace RF-DETR without touching the rest.

- The zone and line are drawn before the model loads. They are saved as fractions of the frame, so
  one file works at any resolution of the same camera view.
- `Zone` crops the frame to the polygon's bounding box before detection, so bags look larger to the
  model. It then drops boxes mostly outside the polygon or covering most of it.
- `clean_boxes` drops boxes whose height/width does not fit the product (`--shape`), then boxes mostly
  inside a better one. Without it, two-bag and half-bag boxes make track IDs jump between bags.
- `BoxSmoother` steadies each tracked box over the last second and holds it through gaps of up to half
  a second. The stock model flips between including and leaving out the bag's folded top, so raw boxes
  jump. Counting and drawing both use the steady box, and only while its bottom centre is in the zone.
- `LineCounter` follows the bottom centre of each box. A track ID is counted once, as soon as it is on
  the arrow side of the line, even if first seen there. The line has no ends; the zone limits it.
- `MODELS` maps `--model` to a loader. A loader returns a function from a BGR image to
  `sv.Detections`; add a model there. Its imports stay inside it, so only the chosen one is loaded.
- Both models use stock COCO weights, which have no bag class. All classes are kept and overlapping
  boxes merged; filtering by class would drop bags detected as "bottle" or "refrigerator".
- ByteTrack comes from `trackers`; `supervision` no longer ships it. Its default thresholds
  (0.6 and 0.7) reject nearly all stock detections of these bags, so both are set lower. Its
  default overlap (0.1) lets an ID move to a neighbouring bag, so it is raised to 0.5.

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
