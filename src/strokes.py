"""線画AIの出力を、描きやすいストロークへ整える。"""

import numpy as np


def _as_float(points: np.ndarray) -> np.ndarray:
    """点列を float32 にする。"""
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def _length(points: np.ndarray) -> float:
    """折れ線の長さを返す。"""
    if len(points) < 2:
        return 0.0
    diffs = np.diff(points, axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def _tangent(points: np.ndarray, at_start: bool) -> np.ndarray:
    """端点付近の進行方向を返す。"""
    if len(points) < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    # 始点側は内向き、終点側は外向きにする
    if at_start:
        vec = points[0] - points[min(3, len(points) - 1)]
    else:
        vec = points[-1] - points[max(0, len(points) - 4)]
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-3:
        return np.array([1.0, 0.0], dtype=np.float32)
    return vec / norm


def _can_join(
    left: np.ndarray,
    right: np.ndarray,
    max_gap: float,
    max_angle_deg: float,
) -> bool:
    """2 本のストロークを自然につなげるなら True。"""
    gap = float(np.hypot(*(left[-1] - right[0])))
    # 離れすぎたらつながない
    if gap > max_gap:
        return False
    dir_left = _tangent(left, at_start=False)
    dir_right = _tangent(right, at_start=True)
    # 右ストロークの始点方向は、始点から内側へ向くので反転して比較する
    dir_right = -dir_right
    dot = float(np.clip(np.dot(dir_left, dir_right), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(dot)))
    return angle <= max_angle_deg


def _cell_key(point: np.ndarray, cell: float) -> tuple[int, int]:
    """端点を格子座標へ変換する。"""
    return int(point[0] // cell), int(point[1] // cell)


def join_strokes(
    strokes: list[np.ndarray],
    max_gap: float = 3.5,
    max_angle_deg: float = 38.0,
) -> list[np.ndarray]:
    """近い端点同士をつないで、長いストロークにする。"""
    items = [_as_float(stroke) for stroke in strokes if len(stroke) >= 2]
    cell = max(1.0, float(max_gap))
    # 近くの候補だけ見るため、数回だけ繰り返す
    for _ in range(6):
        buckets: dict[tuple[int, int], list[tuple[int, str]]] = {}
        for index, stroke in enumerate(items):
            for end_name, point in (("start", stroke[0]), ("end", stroke[-1])):
                key = _cell_key(point, cell)
                buckets.setdefault(key, []).append((index, end_name))
        used = [False] * len(items)
        merged: list[np.ndarray] = []
        changed = False
        for i, current in enumerate(items):
            if used[i]:
                continue
            best_j = -1
            best_mode = ""
            best_gap = max_gap + 1.0
            # 両端の周辺格子だけ探す
            search_points = (current[0], current[-1])
            seen: set[int] = set()
            for point in search_points:
                gx, gy = _cell_key(point, cell)
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        for j, _end_name in buckets.get((gx + ox, gy + oy), []):
                            if j == i or used[j] or j in seen:
                                continue
                            seen.add(j)
                            other = items[j]
                            candidates = (
                                ("end_start", current, other),
                                ("end_end", current, other[::-1]),
                                ("start_start", current[::-1], other),
                                ("start_end", current[::-1], other[::-1]),
                            )
                            for mode, left, right in candidates:
                                if not _can_join(left, right, max_gap, max_angle_deg):
                                    continue
                                gap = float(np.hypot(*(left[-1] - right[0])))
                                if gap < best_gap:
                                    best_gap = gap
                                    best_j = j
                                    best_mode = mode
            if best_j < 0:
                used[i] = True
                merged.append(current)
                continue
            other = items[best_j]
            # 向きを揃えて 1 本にする
            if best_mode == "end_start":
                joined = np.vstack([current, other])
            elif best_mode == "end_end":
                joined = np.vstack([current, other[::-1]])
            elif best_mode == "start_start":
                joined = np.vstack([current[::-1], other])
            else:
                joined = np.vstack([current[::-1], other[::-1]])
            used[i] = True
            used[best_j] = True
            merged.append(joined)
            changed = True
        items = merged
        if not changed:
            break
    return items


def smooth_stroke(points: np.ndarray, iterations: int = 2) -> np.ndarray:
    """角を丸めて、手描きに近い曲線にする。"""
    curve = _as_float(points)
    if len(curve) < 3 or iterations <= 0:
        return curve
    for _ in range(iterations):
        refined = [curve[0]]
        for index in range(len(curve) - 1):
            p0 = curve[index]
            p1 = curve[index + 1]
            # Chaikin で 1/4 と 3/4 の点を置く
            refined.append(0.75 * p0 + 0.25 * p1)
            refined.append(0.25 * p0 + 0.75 * p1)
        refined.append(curve[-1])
        curve = np.asarray(refined, dtype=np.float32)
    return curve


def resample_stroke(points: np.ndarray, step: float = 1.6) -> np.ndarray:
    """一定間隔で点を取り直し、描画を安定させる。"""
    curve = _as_float(points)
    if len(curve) < 2:
        return curve
    sampled = [curve[0]]
    remain = 0.0
    for index in range(len(curve) - 1):
        start = curve[index]
        end = curve[index + 1]
        seg = end - start
        dist = float(np.hypot(seg[0], seg[1]))
        if dist < 1e-3:
            continue
        direction = seg / dist
        travel = step - remain
        while travel <= dist:
            sampled.append(start + direction * travel)
            travel += step
        remain = dist - (travel - step)
    if float(np.hypot(*(sampled[-1] - curve[-1]))) > 0.4:
        sampled.append(curve[-1])
    return np.asarray(sampled, dtype=np.float32)


def refine_strokes(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """線画AIの断片を、つなぎ・平滑化・再サンプルする。"""
    # まず近い線をつなぐ
    joined = join_strokes(strokes)
    refined: list[np.ndarray] = []
    for stroke in joined:
        # 短すぎるゴミは捨てる
        if _length(stroke) < 3.0:
            continue
        smooth = smooth_stroke(stroke, iterations=1)
        sampled = resample_stroke(smooth, step=1.5)
        if len(sampled) >= 2:
            refined.append(np.rint(sampled).astype(np.int32))
    return refined
