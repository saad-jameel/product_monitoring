import cv2
import numpy as np

WINDOW = "Set up counting"
LINE_HELP = "LINE inside the zone: click 2 points | F: flip direction | R: redo | Enter: save | Q: quit"
ZONE_HELP = "ZONE around the bags, tops included: click 3+ points | U: undo | R: redo | Enter: save | Q: quit"
MAX_WIDTH = 1280
YELLOW, BLUE = (0, 255, 255), (255, 160, 0)


def draw_line(image, a, b, color=YELLOW):
    p, q = tuple(map(int, a)), tuple(map(int, b))
    cv2.line(image, p, q, color, 3)
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    tip = (int(mid[0] - dy / length * 60), int(mid[1] + dx / length * 60))
    cv2.arrowedLine(image, tuple(map(int, mid)), tip, color, 3, tipLength=0.35)


def draw_zone(image, points, closed=True):
    cv2.polylines(image, [np.array(points, np.int32)], closed, BLUE, 3)


def line_in_zone(line, zone):
    (x1, y1), (x2, y2) = line
    mid = ((x1 + x2) / 2, (y1 + y2) / 2)
    return cv2.pointPolygonTest(np.array(zone, np.float32), mid, False) >= 0


def _pick(frame, help_text, on_click, on_key, draw):
    scale = min(1.0, MAX_WIDTH / frame.shape[1])
    base = cv2.resize(frame, None, fx=scale, fy=scale)
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            on_click(points, (x, y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            view = base.copy()
            cv2.putText(view, help_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(view, help_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for p in points:
                cv2.circle(view, p, 5, YELLOW, -1)
            draw(view, points, scale)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("r"):
                points.clear()
            elif on_key(points, key, scale):
                return [(x / scale, y / scale) for x, y in points]
    finally:
        cv2.destroyAllWindows()


def pick_zone(frame):
    """Returns the polygon in frame pixels, or None if the user quits."""
    def on_click(points, p):
        if p not in points:
            points.append(p)

    def on_key(points, key, scale):
        if key == ord("u") and points:
            points.pop()
        return key in (10, 13) and len(points) >= 3 and cv2.contourArea(np.array(points, np.int32)) > 0

    def draw(view, points, scale):
        if len(points) > 1:
            draw_zone(view, points, closed=len(points) > 2)

    return _pick(frame, ZONE_HELP, on_click, on_key, draw)


def pick_line(frame, zone):
    """Returns two points in frame pixels, or None if the user quits."""
    def on_click(points, p):
        if len(points) == 2:
            points.clear()
        if p not in points:
            points.append(p)

    def on_key(points, key, scale):
        if key == ord("f"):
            points.reverse()
        return key in (10, 13) and len(points) == 2 and line_in_zone(points, np.array(zone) * scale)

    def draw(view, points, scale):
        draw_zone(view, np.array(zone) * scale)
        if len(points) == 2:
            draw_line(view, *points)

    return _pick(frame, LINE_HELP, on_click, on_key, draw)
