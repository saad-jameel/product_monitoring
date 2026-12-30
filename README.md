# product_monitoring

Counts products on a conveyor belt: RF-DETR detects, ByteTrack tracks, and each product is
counted once when it crosses a line you draw.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/count_bags.py --video path/to/video.mp4
```

A line saved in `output/line.json` is used straight away. If there is none:

1. The first frame opens. Click two points to place the line.
2. The arrow shows the counting direction. Press `F` to flip it, `R` to redo.
3. Press `Enter` to save the line and start. `Q` quits without starting.

The result is saved to `output/counted.mp4`. Use `--new-line` to draw again, for example for
another video or camera view.

On a GPU machine without a screen, draw the line elsewhere first, copy `output/line.json`
over, then run normally:

```bash
python src/count_bags.py --video path/to/video.mp4 --line-only
python src/count_bags.py --video path/to/video.mp4
```

| Option | Default | Use |
|---|---|---|
| `--new-line` | off | draw the line again |
| `--line-only` | off | draw and save the line, then stop |
| `--line-file` | `output/line.json` | keep one line file per camera |
| `--size` | `small` | `nano`, `small`, `medium` or `large` |
| `--threshold` | `0.1` | lowest detection score kept |
| `--track-threshold` | `0.25` | score needed to start tracking an object |
| `--show` | off | watch while it runs |

A GPU is used when PyTorch finds one; otherwise it runs on the CPU, slower.

## Limits

The model is used as downloaded, not trained on these products. It misses many bags, so the
count will be low until it is fine-tuned. Any object type that crosses the line is counted.
