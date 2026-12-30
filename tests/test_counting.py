import cv2
import numpy as np
import pytest
import supervision as sv

import line_picker
import count_bags
from count_bags import GREEN, GREY, box_style, clean_boxes, get_setup, run
from line_counter import LineCounter, load_setup, save_setup
from smoother import BoxSmoother
from zone import Zone

def feed(counter, track_id, *points):
    for p in points:
        counter.update([track_id], [p])


def test_counts_once_when_past_the_line():
    c = LineCounter((0, 50), (100, 50))
    feed(c, 7, (50, 40))
    assert c.count == 0
    feed(c, 7, (50, 60), (50, 45), (50, 70))
    assert c.numbers == {7: 1}


def test_counts_object_first_seen_past_the_line_or_beyond_its_ends():
    c = LineCounter((0, 50), (100, 50))
    feed(c, 1, (50, 60))
    feed(c, 2, (150, 40), (150, 60))
    feed(c, -1, (50, 60))
    assert c.numbers == {1: 1, 2: 2}


def test_flipped_line_counts_the_other_side():
    c = LineCounter((100, 50), (0, 50))
    feed(c, 1, (50, 60))
    assert c.count == 0
    feed(c, 1, (50, 40))
    assert c.count == 1


ZONE = [(0, 0), (200, 0), (200, 100), (0, 100)]
LINE = [(20, 10), (100, 50)]


def test_setup_file_scales_to_other_resolution(tmp_path):
    f = tmp_path / "sub" / "line.json"
    save_setup(f, [(0, 0), (1920, 0), (960, 1080)], [(192, 108), (960, 540)], 1920, 1080)
    zone, line = load_setup(f, 3840, 2160)
    assert np.allclose(zone, [(0, 0), (3840, 0), (1920, 2160)])
    assert np.allclose(line, [(384, 216), (1920, 1080)])


@pytest.fixture
def window(monkeypatch):
    def script(*events):
        """Tuples are clicks, other values are keys."""
        events, state, cv = list(events), {}, line_picker.cv2
        for name in ("namedWindow", "imshow", "destroyAllWindows"):
            monkeypatch.setattr(cv, name, lambda *a: None)
        monkeypatch.setattr(cv, "getWindowProperty", lambda *a: 1)
        monkeypatch.setattr(cv, "setMouseCallback", lambda w, f: state.update(f=f))

        def wait(_):
            while isinstance(events[0], tuple):
                state["f"](cv.EVENT_LBUTTONDOWN, *events.pop(0), 0, None)
            return events.pop(0)

        monkeypatch.setattr(cv, "waitKey", wait)
        return events
    return script


BIG = np.zeros((1440, 2560, 3), np.uint8)
BIG_ZONE = [(0, 0), (2000, 0), (2000, 1200), (0, 1200)]


def test_line_picker_flips_and_returns_full_size_points(window):
    window((100, 200), (300, 400), ord("f"), 13)
    assert line_picker.pick_line(BIG, BIG_ZONE) == [(600, 800), (200, 400)]


def test_line_picker_refuses_line_outside_zone(window):
    left = window((1100, 650), (1200, 700), 13, (100, 200), (300, 400), 13)
    assert line_picker.pick_line(BIG, BIG_ZONE) == [(200, 400), (600, 800)]
    assert not left


def test_zone_picker_needs_three_points_and_undoes(window):
    window((10, 10), (200, 10), 13, (500, 500), ord("u"), (200, 100), 13)
    assert line_picker.pick_zone(BIG) == [(20, 20), (400, 20), (400, 200)]


def test_zone_crops_shifts_and_drops_outside_boxes():
    zone = Zone([(100, 50), (300, 50), (300, 250), (100, 250)], 400, 300)
    seen = []

    def detect(crop):
        seen.append(crop.shape)
        boxes = [[10, 10, 60, 90], [0, 0, 200, 200], [180, 180, 200, 200]]
        return sv.Detections(xyxy=np.array(boxes, float), confidence=np.ones(3), class_id=np.zeros(3, int))

    out = zone.detect(np.zeros((300, 400, 3), np.uint8), detect)
    assert seen == [(200, 200, 3)]
    assert out.xyxy.tolist() == [[110, 60, 160, 140], [280, 230, 300, 250]]


def test_slanted_zone_drops_box_in_the_crop_but_outside_the_polygon():
    zone = Zone([(0, 0), (200, 200), (0, 200)], 200, 200)
    assert zone.keep(np.array([[10, 120, 50, 180], [150, 10, 190, 60]], float)).tolist() == [True, False]


def test_box_keeps_tracking_id_before_and_after_counting():
    c = LineCounter((0, 50), (100, 50))
    feed(c, 4, (50, 40))
    assert box_style(c, 4) == (GREY, "id 4")
    feed(c, 4, (50, 60))
    assert box_style(c, 4) == (GREEN, "bag 1 (id 4)")


def test_clean_boxes_drops_wide_boxes_and_half_bags():
    boxes = np.array([[0, 0, 100, 250], [0, 100, 60, 240], [0, 0, 300, 250], [200, 0, 300, 250]], float)
    found = sv.Detections(xyxy=boxes, confidence=np.array([0.5, 0.4, 0.9, 0.3]), class_id=np.array([1, 2, 3, 1]))
    assert clean_boxes(found, (1.7, 3.6)).xyxy.tolist() == [boxes[0].tolist(), boxes[3].tolist()]
    assert len(clean_boxes(sv.Detections.empty(), (1.7, 3.6))) == 0


def test_zone_outline_is_faint():
    frame = np.full((100, 200, 3), 100, np.uint8)
    Zone([(10, 10), (150, 10), (150, 90)], 200, 100).draw(frame, 0.15)
    assert frame[10, 80].tolist() == [123, 109, 85] and frame[50, 100].tolist() == [100, 100, 100]


def test_run_counts_moving_bags_and_ignores_machine_outside_zone(tmp_path):
    video, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (640, 360))
    for _ in range(120):
        w.write(np.zeros((360, 640, 3), np.uint8))
    w.release()
    frame_no = iter(range(120))
    zone = [(0, 60), (640, 60), (640, 240), (0, 240)]

    def detect(crop):
        assert crop.shape[:2] == (180, 640)
        n = next(frame_no)
        xs = [n * 5 - 150 * k for k in range(3)] if n % 6 else []
        boxes = [[x, 40, x + 60, 160] for x in xs if 0 <= x <= 580]
        boxes.append([n * 4, 100, n * 4 + 160, 420])
        return sv.Detections(xyxy=np.array(boxes, float), confidence=np.full(len(boxes), 0.3),
                             class_id=np.zeros(len(boxes), int))

    assert run(video, zone, ((200, 240), (200, 60)), detect, out, 0.25) == 3
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 120


@pytest.fixture
def drawn(monkeypatch):
    calls = []
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(count_bags, "pick_zone", lambda _: calls.append("zone") or ZONE)
    monkeypatch.setattr(count_bags, "pick_line", lambda *_: calls.append("line") or LINE)
    return calls


FRAME = np.zeros((100, 200, 3), np.uint8)


def test_setup_is_drawn_once_then_reused(tmp_path, drawn):
    f = tmp_path / "line.json"
    get_setup(FRAME, f)
    zone, line = get_setup(FRAME, f)
    assert drawn == ["zone", "line"] and np.allclose(zone, ZONE) and np.allclose(line, LINE)
    get_setup(FRAME, f, new_line=True)
    assert drawn[2:] == ["line"]
    get_setup(FRAME, f, new_zone=True)
    assert drawn[3:] == ["zone", "line"]


def test_old_line_only_file_asks_for_zone_and_line(tmp_path, drawn):
    f = tmp_path / "line.json"
    f.write_text('{"line": [0.1, 0.1, 0.5, 0.5]}')
    get_setup(FRAME, f)
    assert drawn == ["zone", "line"]


def test_nothing_starts_without_zone_and_line(tmp_path, monkeypatch, drawn):
    f = tmp_path / "line.json"
    monkeypatch.setattr(count_bags, "pick_line", lambda *_: None)
    with pytest.raises(SystemExit, match="nothing started"):
        get_setup(FRAME, f)
    assert not f.exists()
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(count_bags.sys, "platform", "linux")
    with pytest.raises(SystemExit, match="no screen"):
        get_setup(FRAME, f)


def test_model_option_picks_the_loader(monkeypatch):
    pytest.importorskip("torch")
    asked = []
    monkeypatch.setitem(count_bags.MODELS, "yolo26", lambda *a: asked.append(a) or "detector")
    assert count_bags.load_detector("yolo26", "small", 0.1) == "detector"
    assert asked == [("small", 0.1)]


def test_smoother_steadies_a_flipping_edge_and_follows_motion():
    s, shown = BoxSmoother(fps=24), []
    for n in range(72):
        top = 180 if n % 5 == 0 else 100
        _, boxes = s.update([3], [[n * 4, top, n * 4 + 100, 400]])
        shown.append(boxes[0])
    shown = np.array(shown)[30:]
    assert np.abs(np.diff(shown[:, 1])).max() < 5
    assert np.abs(shown[:, 0] - np.arange(30, 72) * 4).max() < 8


def test_smoother_holds_a_missed_box_briefly_then_drops_it():
    s = BoxSmoother(fps=24)
    for n in range(24):
        s.update([3, -1], [[n * 4, 0, n * 4 + 100, 200], [0, 0, 9, 9]])
    held = [s.update([], np.empty((0, 4))) for _ in range(13)]
    assert held[0][0].tolist() == [3] and held[5][1][0][0] > held[0][1][0][0]
    assert len(held[11][0]) == 1 and len(held[12][0]) == 0
