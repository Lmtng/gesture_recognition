"""基于 MediaPipe 关键点顺序的规则分类器，支持图像平面内旋转。"""
import math

LABELS = ("palm", "fist", "one", "peace")
FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def _points(landmarks, width, height):
    if width <= 0 or height <= 0 or not math.isfinite(width + height):
        raise ValueError("图像尺寸必须为有限正数")
    if len(landmarks) != 21:
        raise ValueError("必须提供 21 个关键点")
    points = []
    for point in landmarks:
        if isinstance(point, dict):
            x, y = point["x"], point["y"]
        elif hasattr(point, "x"):
            x, y = point.x, point.y
        else:
            x, y = point[:2]
        x, y = float(x) * width, float(y) * height
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("关键点坐标必须为有限值")
        points.append((x, y))
    return points


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle(a, b, c):
    u, v = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*u) * math.hypot(*v)
    if norm < 1e-9:
        return None
    cosine = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / norm))
    return math.degrees(math.acos(cosine))


def classify_gesture(landmarks, width, height, method="angle"):
    """根据 21 个归一化关键点返回 palm、fist、one、peace 或 unknown。

    使用按图像尺寸校正的二维几何，不使用 z 坐标和拇指状态。
    无效输入触发 ValueError；不明确或退化几何返回 unknown。
    阈值为开发组复核后保留的默认值，并非优化得到的参数。
    """
    if method not in ("position", "angle"):
        raise ValueError("方法必须为 position 或 angle")
    p = _points(landmarks, width, height)
    scale = _distance(p[0], p[9])
    if scale < 1e-9:
        return "unknown"
    states = []
    for mcp, pip, dip, tip in FINGERS:
        if any(_distance(p[a], p[b]) < 1e-9 for a, b in ((mcp, pip), (pip, dip), (dip, tip))):
            return "unknown"
        if method == "position":
            # 计算指尖相对近端指间关节的径向位移。
            delta = (_distance(p[tip], p[0]) - _distance(p[pip], p[0])) / scale
            state = True if delta > 0.15 else False if delta < -0.05 else None
        else:
            angles = (_angle(p[mcp], p[pip], p[dip]), _angle(p[pip], p[dip], p[tip]))
            if None in angles:
                return "unknown"
            state = True if min(angles) >= 160 else False if min(angles) <= 120 else None
        states.append(state)
    if None in states:
        return "unknown"
    return {
        (True, True, True, True): "palm",
        (False, False, False, False): "fist",
        (True, False, False, False): "one",
        (True, True, False, False): "peace",
    }.get(tuple(states), "unknown")
