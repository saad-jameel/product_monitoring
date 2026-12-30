# python src/count_bags.py --video path/to/video.mp4
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from line_counter import LineCounter, load_setup, save_setup
from line_picker import draw_line, line_in_zone, pick_line, pick_zone
from smoother import BoxSmoother
from zone import Zone

GREY, GREEN = (160, 160, 160), (0, 200, 0)
ZONE_OPACITY = 0.15
OUTPUT_WIDTH = 1920
SHAPE = (1.7, 3.6)


def load_rfdetr(size, threshold):
    import rfdetr

    model = getattr(rfdetr, f"RFDETR{size.capitalize()}")()

    def detect(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return model.predict(rgb, threshold=threshold, include_source_image=False)

    return detect


def load_yolo26(size, threshold):
    from ultralytics import YOLO

    model = YOLO(f"yolo26{size[0]}.pt")

    def detect(frame):
        return sv.Detections.from_ultralytics(model.predict(frame, conf=threshold, verbose=False)[0])

    return detect


MODELS = {"rfdetr": load_rfdetr, "yolo26": load_yolo26}


def load_detector(model, size, threshold):
    import torch

    print(f"model: {model} {size}, device:", "GPU" if torch.cuda.is_available() else "CPU (slow)")
    return MODELS[model](size, threshold)


def make_tracker(fps, track_threshold):
    return ByteTrackTracker(
        frame_rate=fps,
        lost_track_buffer=60,
        track_activation_threshold=track_threshold,
        high_conf_det_threshold=track_threshold,
        minimum_iou_threshold=0.5,
    )


def bottom_centres(xyxy):
    return [((x1 + x2) / 2, y2) for x1, _, x2, y2 in xyxy.tolist()]


def box_style(counter, track_id):
    number = counter.numbers.get(int(track_id))
    if number is None:
        return GREY, f"id {track_id}"
    return GREEN, f"bag {number} (id {track_id})"


def clean_boxes(found, shape):
    """Drops boxes of the wrong shape, then boxes that mostly overlap a better one."""
    if len(found) == 0:
        return found
    w, h = (found.xyxy[:, 2:] - found.xyxy[:, :2]).T
    ratio = h / np.maximum(w, 1)
    found = found[(ratio >= shape[0]) & (ratio <= shape[1])]
    return found.with_nms(threshold=0.5, class_agnostic=True, overlap_metric=sv.OverlapMetric.IOS)


def draw(frame, ids, boxes, points, counter, zone):
    for track_id, box, point in zip(ids, boxes.astype(int), points):
        color, label = box_style(counter, track_id)
        x1, y1, x2, y2 = box.tolist()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.circle(frame, tuple(map(int, point)), 6, color, -1)
        cv2.putText(frame, label, (x1, max(y1 - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    zone.draw(frame, ZONE_OPACITY)
    draw_line(frame, counter.a, counter.b)
    cv2.putText(frame, f"count: {counter.count}", (30, frame.shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 2, GREEN, 5)


def run(video, zone_points, line, detect, output, track_threshold, show=False, shape=SHAPE):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, OUTPUT_WIDTH / width)
    size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {output}")

    tracker, counter = make_tracker(fps, track_threshold), LineCounter(*line)
    zone, smoother = Zone(zone_points, width, height), BoxSmoother(fps)
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tracked = tracker.update(clean_boxes(zone.detect(frame, detect), shape))
            found_ids = tracked.tracker_id if tracked.tracker_id is not None else []
            ids, boxes = smoother.update(found_ids, tracked.xyxy)
            inside = np.array([zone.contains(p) for p in bottom_centres(boxes)], bool)
            ids, boxes = ids[inside], boxes[inside]
            points = bottom_centres(boxes)
            for track_id in counter.update(ids, points):
                print(f"{index / fps:7.2f}s  bag {counter.numbers[track_id]}  (track {track_id})", flush=True)
            draw(frame, ids, boxes, points, counter, zone)
            small = cv2.resize(frame, size)
            writer.write(small)
            if show:
                cv2.imshow("Counting (Q to stop)", small)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            index += 1
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()
    return counter.count


def get_setup(frame, path, new_line=False, new_zone=False):
    height, width = frame.shape[:2]
    zone, line = load_setup(path, width, height)
    if new_zone or zone is None:
        zone = line = None
    elif new_line or not line_in_zone(line or [(-1, -1)] * 2, zone):
        line = None
    if line is not None:
        print(f"using saved zone and line: {path} (--new-zone or --new-line to draw again)")
        return zone, line
    if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        sys.exit(f"no zone and line in {path} and no screen to draw them: "
                 "run --setup-only on a computer with a screen")
    zone = zone or pick_zone(frame)
    line = zone and pick_line(frame, zone)
    if not line:
        sys.exit("zone and line not finished, nothing started")
    save_setup(path, zone, line, width, height)
    print("zone and line saved to", path)
    return zone, line


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--line-file", default="output/line.json")
    p.add_argument("--new-line", action="store_true", help="draw the line again, keep the zone")
    p.add_argument("--new-zone", action="store_true", help="draw the zone and the line again")
    p.add_argument("--setup-only", "--line-only", action="store_true", help="save the zone and line, then exit")
    p.add_argument("--model", default="rfdetr", choices=list(MODELS))
    p.add_argument("--size", default="small", choices=["nano", "small", "medium", "large"])
    p.add_argument("--threshold", type=float, default=0.1, help="lowest detection score kept")
    p.add_argument("--track-threshold", type=float, default=0.25, help="score needed to start a track")
    p.add_argument("--shape", type=float, nargs=2, default=SHAPE, metavar=("MIN", "MAX"),
                   help="allowed box height divided by width")
    p.add_argument("--output", default="output/counted.mp4")
    p.add_argument("--show", action="store_true", help="show the video while it runs")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"cannot read video: {args.video}")

    zone, line = get_setup(frame, args.line_file, args.new_line, args.new_zone)
    if args.setup_only:
        return

    detect = load_detector(args.model, args.size, args.threshold)
    total = run(args.video, zone, line, detect, args.output, args.track_threshold, args.show, args.shape)
    print(f"total: {total}\nvideo: {args.output}")


if __name__ == "__main__":
    main()
