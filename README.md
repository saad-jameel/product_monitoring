# product_monitoring

Counts products on a conveyor belt: RF-DETR or YOLO26 detects, ByteTrack tracks, and each product is
counted once when it is past a line you draw. Only the zone you draw is searched.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/count_bags.py --video path/to/video.mp4
```

A zone and line saved in `output/line.json` are used straight away. If there are none, the first
frame opens twice:

1. **Zone:** click around the bags on the near part of the belt, tops included. `U` undoes a
   point, `R` starts again, `Enter` saves. Only this area is searched.
2. **Line:** click two points inside the zone. Leave room before the line, so a bag is seen before
   it crosses. The arrow shows the counting direction; `F` flips it. `Enter` saves and starts.

`Q` quits without starting. The result is saved to `output/counted.mp4`.

| Box colour | Meaning |
|---|---|
| Grey | tracked, not past the line yet |
| Green | past the line and counted, with its bag number and tracking ID |

On a GPU machine without a screen, draw them elsewhere first, copy `output/line.json` over, then
run normally:

```bash
python src/count_bags.py --video path/to/video.mp4 --setup-only
python src/count_bags.py --video path/to/video.mp4
```

| Option | Default | Use |
|---|---|---|
| `--new-zone` | off | draw the zone and line again, for example for another camera |
| `--new-line` | off | draw only the line again |
| `--setup-only` | off | save the zone and line, then stop |
| `--line-file` | `output/line.json` | keep one file per camera |
| `--model` | `rfdetr` | `rfdetr` or `yolo26` |
| `--size` | `small` | `nano`, `small`, `medium` or `large` |
| `--threshold` | `0.1` | lowest detection score kept |
| `--track-threshold` | `0.25` | score needed to start tracking an object |
| `--shape` | `1.7 3.6` | allowed box height divided by width; change it for another product |
| `--show` | off | watch while it runs |

A GPU is used when PyTorch finds one; otherwise it runs on the CPU, slower.

To compare models on the same zone and line, give each run its own output:

```bash
python src/count_bags.py --video path/to/video.mp4 --model yolo26 --output output/yolo26.mp4
```

## Limits

YOLO26 (Ultralytics) is AGPL-3.0: a closed commercial product needs their paid licence. RF-DETR in
these sizes is Apache 2.0.

The model is used as downloaded, not trained on these products. It misses many bags, so the
count can be wrong until it is fine-tuned. Any object of the right shape past the line is counted.
