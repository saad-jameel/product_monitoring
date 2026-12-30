from collections import deque

import numpy as np


class BoxSmoother:
    """Steadies each tracked box over time and holds it through short detection gaps."""

    def __init__(self, fps, top_window_s=1.0, window_s=0.6, hold_s=0.5, gain=0.15):
        self.window = max(int(top_window_s * fps), 3)
        self.short = max(int(window_s * fps), 3)
        self.hold = int(hold_s * fps)
        self.gain = gain
        self.frame = -1
        self.tracks = {}

    def update(self, ids, boxes):
        """Returns ids and steady boxes for this frame, held ones included."""
        self.frame += 1
        for track_id, box in zip(ids, boxes):
            if track_id < 0:
                continue
            track = self.tracks.setdefault(int(track_id), {"seen": deque(maxlen=self.window), "box": None})
            track["seen"].append((self.frame, np.array(box, float)))
        self.tracks = {i: t for i, t in self.tracks.items() if self.frame - t["seen"][-1][0] <= self.hold}
        for track in self.tracks.values():
            self._step(track)
        if not self.tracks:
            return np.empty(0, int), np.empty((0, 4))
        return np.array(list(self.tracks)), np.array([t["box"] for t in self.tracks.values()])

    def _step(self, track):
        times = np.array([t for t, _ in track["seen"]], float)
        boxes = np.array([b for _, b in track["seen"]])
        speed, target = self._fit(times[-self.short:], boxes[-self.short:])
        top_speed, top_target = self._fit(times, boxes)
        speed[1], target[1] = top_speed[1], top_target[1]
        if track["box"] is None:
            track["box"] = target
        else:
            moved = track["box"] + speed
            track["box"] = moved + self.gain * (target - moved)

    def _fit(self, times, boxes):
        half, speed = len(times) // 2, np.zeros(4)
        if half >= 2:
            gap = (times[half:2 * half] - times[:half])[:, None]
            speed = np.median((boxes[half:2 * half] - boxes[:half]) / gap, axis=0)
        return speed, np.median(boxes + speed * (self.frame - times)[:, None], axis=0)
