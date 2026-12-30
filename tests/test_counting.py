import cv2
import numpy as np
import pytest
import supervision as sv

import line_picker
import count_bags
from count_bags import get_line, run
from line_counter import LineCounter, load_line, save_line

DOWN = ((100, 50), (0, 50))


def feed(counter, track_id, *points):
    for p in points:
        counter.update([track_id], [p])


def test_counts_once_in_arrow_direction():
    c = LineCounter((0, 50), (100, 50))
    feed(c, 1, (50, 40), (50, 60), (50, 45), (50, 60))
    assert c.count == 1


def test_ignores_wrong_direction_and_flip_reverses_it():
    c = LineCounter((0, 50), (100, 50))
    feed(c, 1, (50, 60), (50, 40))
    assert c.count == 0
    c = LineCounter(*DOWN)
    feed(c, 1, (50, 60), (50, 40))
    assert c.count == 1


def test_ignores_crossing_beyond_line_ends_and_untracked():
    c = LineCounter((0, 50), (100, 50))
    feed(c, 1, (150, 40), (150, 60))
    feed(c, -1, (50, 40), (50, 60))
    feed(c, 2, (50, 60), (50, 70))
    assert c.count == 0


def test_line_file_scales_to_other_resolution(tmp_path):
    f = tmp_path / "sub" / "line.json"
    save_line(f, (192, 108), (960, 540), 1920, 1080)
    a, b = load_line(f, 3840, 2160)
    assert a == pytest.approx((384, 216)) and b == pytest.approx((1920, 1080))


def test_picker_returns_full_size_points_after_flip(monkeypatch):
    keys = iter([255, ord("f"), 13])
    state = {}
    cv = line_picker.cv2
    monkeypatch.setattr(cv, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv, "imshow", lambda *a: None)
    monkeypatch.setattr(cv, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv, "setMouseCallback", lambda w, f: state.update(f=f))

    def wait(_):
        if "done" not in state:
            state["done"] = True
            state["f"](cv.EVENT_LBUTTONDOWN, 100, 200, 0, None)
            state["f"](cv.EVENT_LBUTTONDOWN, 300, 400, 0, None)
        return next(keys)

    monkeypatch.setattr(cv, "waitKey", wait)
    a, b = line_picker.pick_line(np.zeros((1440, 2560, 3), np.uint8))
    assert (a, b) == ((600, 800), (200, 400))


def test_run_counts_moving_bags_through_missed_frames(tmp_path):
    video, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (640, 360))
    for _ in range(120):
        w.write(np.zeros((360, 640, 3), np.uint8))
    w.release()
    frame_no = iter(range(120))

    def detect(_):
        n = next(frame_no)
        xs = [n * 5 - 150 * k for k in range(3)] if n % 6 else []
        boxes = [[x, 100, x + 60, 220] for x in xs if 0 <= x <= 580]
        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(xyxy=np.array(boxes, float), confidence=np.full(len(boxes), 0.3),
                             class_id=np.zeros(len(boxes), int))

    assert run(video, ((200, 360), (200, 0)), detect, out, 0.25) == 3
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 120


def test_line_is_drawn_once_then_reused_until_redraw(tmp_path, monkeypatch):
    f, frame, drawn = tmp_path / "line.json", np.zeros((100, 200, 3), np.uint8), []
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(count_bags, "pick_line", lambda _: drawn.append(1) or ((20, 10), (100, 50)))
    get_line(frame, f)
    assert get_line(frame, f) == ((20, 10), (100, 50)) and len(drawn) == 1
    get_line(frame, f, redraw=True)
    assert len(drawn) == 2


def test_nothing_starts_without_a_line(tmp_path, monkeypatch):
    f, frame = tmp_path / "line.json", np.zeros((100, 200, 3), np.uint8)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(count_bags, "pick_line", lambda _: None)
    with pytest.raises(SystemExit, match="nothing started"):
        get_line(frame, f)
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(count_bags.sys, "platform", "linux")
    with pytest.raises(SystemExit, match="no screen"):
        get_line(frame, f)
