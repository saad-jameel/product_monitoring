import cv2

WINDOW = "Place the counting line"
HELP = "click 2 points | F: flip direction | R: redo | Enter: start | Q: quit"
MAX_WIDTH = 1280


def draw_line(image, a, b, color=(0, 255, 255)):
    p, q = tuple(map(int, a)), tuple(map(int, b))
    cv2.line(image, p, q, color, 3)
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    tip = (int(mid[0] - dy / length * 60), int(mid[1] + dx / length * 60))
    cv2.arrowedLine(image, tuple(map(int, mid)), tip, color, 3, tipLength=0.35)


def pick_line(frame):
    """Returns two points in frame pixels, or None if the user quits."""
    scale = min(1.0, MAX_WIDTH / frame.shape[1])
    base = cv2.resize(frame, None, fx=scale, fy=scale)
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) == 2:
                points.clear()
            if (x, y) not in points:
                points.append((x, y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            view = base.copy()
            cv2.putText(view, HELP, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(view, HELP, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            for p in points:
                cv2.circle(view, p, 5, (0, 255, 255), -1)
            if len(points) == 2:
                draw_line(view, *points)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("r"):
                points.clear()
            if key == ord("f"):
                points.reverse()
            if key in (10, 13) and len(points) == 2:
                return tuple((x / scale, y / scale) for x, y in points)
    finally:
        cv2.destroyAllWindows()
