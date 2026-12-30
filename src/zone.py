import cv2
import numpy as np

from line_picker import BLUE


class Zone:
    """Polygon in frame pixels: crops the frame for detection and drops boxes outside it."""

    def __init__(self, points, width, height, min_inside=0.6, max_share=0.7):
        self.points = np.array(points, np.float32)
        x1, y1 = np.floor(self.points.min(0)).astype(int)
        x2, y2 = np.ceil(self.points.max(0)).astype(int)
        self.x1, self.y1 = max(int(x1), 0), max(int(y1), 0)
        self.x2, self.y2 = min(int(x2), width), min(int(y2), height)
        self.min_inside, self.max_share = min_inside, max_share
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [self.points.astype(np.int32)], 1)
        self.area = int(mask.sum())
        self._sum = cv2.integral(mask)
        outline = np.zeros((height, width), np.uint8)
        cv2.polylines(outline, [self.points.astype(np.int32)], True, 1, 3)
        self._outline = np.nonzero(outline)

    def draw(self, frame, opacity):
        frame[self._outline] = frame[self._outline] * (1 - opacity) + np.array(BLUE) * opacity

    def contains(self, point):
        return cv2.pointPolygonTest(self.points, (float(point[0]), float(point[1])), False) >= 0

    def detect(self, frame, detect):
        found = detect(frame[self.y1:self.y2, self.x1:self.x2].copy())
        if len(found) == 0:
            return found
        found.xyxy = found.xyxy + np.array([self.x1, self.y1, self.x1, self.y1])
        return found[self.keep(found.xyxy)]

    def keep(self, xyxy):
        h, w = self._sum.shape[0] - 1, self._sum.shape[1] - 1
        b = np.round(xyxy).astype(int)
        x1, x2 = b[:, 0].clip(0, w), b[:, 2].clip(0, w)
        y1, y2 = b[:, 1].clip(0, h), b[:, 3].clip(0, h)
        s = self._sum
        inside = s[y2, x2] - s[y1, x2] - s[y2, x1] + s[y1, x1]
        area = np.maximum((x2 - x1) * (y2 - y1), 1)
        return (inside / area >= self.min_inside) & (inside <= self.max_share * self.area)
