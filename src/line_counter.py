import json
from pathlib import Path


def side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


class LineCounter:
    """Counts each track ID once, when it crosses from the back of line a-b to the front."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.count = 0
        self.numbers = {}
        self._last = {}

    def is_past(self, point):
        return side(self.a, self.b, point) > 0

    def update(self, ids, points):
        new = []
        for track_id, point in zip(ids, points):
            track_id = int(track_id)
            if track_id < 0:
                continue
            prev = self._last.get(track_id)
            self._last[track_id] = point
            if prev is None or track_id in self.numbers:
                continue
            if self._crossed(prev, point):
                self.count += 1
                self.numbers[track_id] = self.count
                new.append(track_id)
        return new

    def _crossed(self, prev, cur):
        if self.is_past(prev) or not self.is_past(cur):
            return False
        return side(prev, cur, self.a) * side(prev, cur, self.b) <= 0


def save_line(path, a, b, width, height):
    line = [a[0] / width, a[1] / height, b[0] / width, b[1] / height]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"line": line}))


def load_line(path, width, height):
    x1, y1, x2, y2 = json.loads(Path(path).read_text())["line"]
    return (x1 * width, y1 * height), (x2 * width, y2 * height)
