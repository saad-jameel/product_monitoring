import json
from pathlib import Path


def side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


class LineCounter:
    """Counts each track ID once, as soon as it is past line a-b on the arrow side."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.numbers = {}

    @property
    def count(self):
        return len(self.numbers)

    def update(self, ids, points):
        new = []
        for track_id, point in zip(ids, points):
            track_id = int(track_id)
            if track_id >= 0 and track_id not in self.numbers and side(self.a, self.b, point) > 0:
                self.numbers[track_id] = self.count + 1
                new.append(track_id)
        return new


def save_setup(path, zone, line, width, height):
    def scaled(points):
        return [[x / width, y / height] for x, y in points]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"line": sum(scaled(line), []), "zone": scaled(zone)}))


def load_setup(path, width, height):
    """Returns zone and line in pixels; either is None if the file does not have it."""
    if not Path(path).exists():
        return None, None
    data = json.loads(Path(path).read_text())
    zone, line = data.get("zone"), data.get("line")
    if zone:
        zone = [(x * width, y * height) for x, y in zone]
    if line:
        x1, y1, x2, y2 = line
        line = [(x1 * width, y1 * height), (x2 * width, y2 * height)]
    return zone or None, line or None
