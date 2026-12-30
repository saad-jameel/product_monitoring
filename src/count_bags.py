# python src/count_bags.py --video path/to/video.mp4
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from trackers import ByteTrackTracker

from line_counter import LineCounter, load_line, save_line
from line_picker import draw_line, pick_line

GREY, GREEN = (160, 160, 160), (0, 200, 0)
OUTPUT_WIDTH = 1920


def load_detector(size, threshold):
    import rfdetr
    import torch

    print("device:", "GPU" if torch.cuda.is_available() else "CPU (slow)")
    model = getattr(rfdetr, f"RFDETR{size.capitalize()}")()

    def detect(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        found = model.predict(rgb, threshold=threshold, include_source_image=False)
        return found.with_nms(threshold=0.5, class_agnostic=True)

    return detect


def make_tracker(fps, track_threshold):
    return ByteTrackTracker(
        frame_rate=fps,
        lost_track_buffer=60,
        track_activation_threshold=track_threshold,
        high_conf_det_threshold=track_threshold,
    )


def bottom_centres(xyxy):
    return [((x1 + x2) / 2, y2) for x1, _, x2, y2 in xyxy.tolist()]


def draw(frame, tracked, points, counter):
    for box, track_id, point in zip(tracked.xyxy.astype(int), tracked.tracker_id, points):
        if track_id < 0:
            continue
        number = counter.numbers.get(int(track_id))
        color = GREY if number is None else GREEN
        label = f"id {track_id}" if number is None else f"bag {number}"
        x1, y1, x2, y2 = box.tolist()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.circle(frame, tuple(map(int, point)), 6, color, -1)
        cv2.putText(frame, label, (x1, max(y1 - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    draw_line(frame, counter.a, counter.b)
    cv2.putText(frame, f"count: {counter.count}", (30, frame.shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 2, GREEN, 5)


def run(video, line, detect, output, track_threshold, show=False):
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
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tracked = tracker.update(detect(frame))
            if tracked.tracker_id is None:
                tracked.tracker_id = np.full(len(tracked), -1)
            points = bottom_centres(tracked.xyxy)
            for track_id in counter.update(tracked.tracker_id, points):
                print(f"{index / fps:7.2f}s  bag {counter.numbers[track_id]}  (track {track_id})", flush=True)
            draw(frame, tracked, points, counter)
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


def get_line(frame, line_file, redraw=False):
    height, width = frame.shape[:2]
    if Path(line_file).exists() and not redraw:
        print(f"using saved line: {line_file} (--new-line to draw again)")
        return load_line(line_file, width, height)
    if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        sys.exit(f"no line at {line_file} and no screen to draw one: run --line-only on a computer with a screen")
    line = pick_line(frame)
    if line is None:
        sys.exit("no line placed, nothing started")
    save_line(line_file, *line, width, height)
    print("line saved to", line_file)
    return line


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--line-file", default="output/line.json")
    p.add_argument("--new-line", action="store_true", help="draw again even if a line is saved")
    p.add_argument("--line-only", action="store_true", help="draw and save the line, then exit")
    p.add_argument("--size", default="small", choices=["nano", "small", "medium", "large"])
    p.add_argument("--threshold", type=float, default=0.1, help="lowest detection score kept")
    p.add_argument("--track-threshold", type=float, default=0.25, help="score needed to start a track")
    p.add_argument("--output", default="output/counted.mp4")
    p.add_argument("--show", action="store_true", help="show the video while it runs")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"cannot read video: {args.video}")

    line = get_line(frame, args.line_file, args.new_line or args.line_only)
    if args.line_only:
        return

    detect = load_detector(args.size, args.threshold)
    total = run(args.video, line, detect, args.output, args.track_threshold, args.show)
    print(f"total: {total}\nvideo: {args.output}")


if __name__ == "__main__":
    main()
