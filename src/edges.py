"""淵検出、輪郭抽出、簡略化、プレビュー生成。"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EdgeParams:
    """輪郭抽出の設定。"""

    do_edge: bool = True
    invert: bool = False
    threshold1: int = 30
    threshold2: int = 120
    min_path_length: int = 8
    simplify: float = 1.2
    min_step: float = 1.5


def to_binary_map(image: np.ndarray, params: EdgeParams) -> np.ndarray:
    """入力画像を描画対象の二値マップへ変換する。"""
    # カラーならグレースケールへ落とす
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    # 必要なら明暗を反転する
    if params.invert:
        gray = 255 - gray
    # 淵検出が有効なら Canny を使う
    if params.do_edge:
        # ノイズを少し落としてからエッジを取る
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.Canny(
            blurred,
            threshold1=int(params.threshold1),
            threshold2=int(params.threshold2),
        )
        return binary
    # 淵検出しない場合は暗い線を残す
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _contour_length(points: np.ndarray) -> float:
    """折れ線の長さを返す。"""
    # 点が 1 つ以下なら長さ 0
    if len(points) < 2:
        return 0.0
    # 隣接点の距離を合計する
    diffs = np.diff(points.astype(np.float32), axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def _decimate(points: np.ndarray, min_step: float) -> np.ndarray:
    """近すぎる点を間引く。"""
    # 点が少なければそのまま返す
    if len(points) <= 2 or min_step <= 0:
        return points
    kept = [points[0]]
    # 直前に採用した点から一定距離以上離れた点だけ残す
    for point in points[1:-1]:
        last = kept[-1]
        dist = float(np.hypot(point[0] - last[0], point[1] - last[1]))
        if dist >= min_step:
            kept.append(point)
    # 終点は必ず残す
    kept.append(points[-1])
    return np.asarray(kept, dtype=np.int32)


def extract_contours(
    image: np.ndarray,
    params: EdgeParams,
) -> list[np.ndarray]:
    """二値マップから描画用の折れ線リストを作る。"""
    # 淵マップを作る
    binary = to_binary_map(image, params)
    # 輪郭を全部拾う
    found, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    contours: list[np.ndarray] = []
    # 各輪郭を簡略化して短いものを捨てる
    for raw in found:
        # (N, 1, 2) を (N, 2) にする
        points = raw.reshape(-1, 2)
        # 短すぎる輪郭はノイズとして捨てる
        if len(points) < 2:
            continue
        if _contour_length(points) < float(params.min_path_length):
            continue
        # 折れ線を簡略化する
        if params.simplify > 0:
            approx = cv2.approxPolyDP(
                points.reshape(-1, 1, 2),
                float(params.simplify),
                False,
            )
            points = approx.reshape(-1, 2)
        # 近接点を間引く
        points = _decimate(points, float(params.min_step))
        # 間引き後も 2 点未満なら捨てる
        if len(points) < 2:
            continue
        contours.append(points.astype(np.int32))
    # 近い輪郭から描く順へ並べ替える
    return sort_contours_nearest(contours)


def sort_contours_nearest(contours: list[np.ndarray]) -> list[np.ndarray]:
    """移動距離が短くなるよう、近い輪郭から並べる。"""
    # 空ならそのまま返す
    if not contours:
        return []
    remaining = contours.copy()
    ordered: list[np.ndarray] = []
    # 始点は原点付近から探す
    last = np.array([0, 0], dtype=np.int32)
    while remaining:
        # 現在位置から最も近い開始点を持つ輪郭を選ぶ
        best_index = 0
        best_dist = float("inf")
        reverse = False
        for index, contour in enumerate(remaining):
            start = contour[0]
            end = contour[-1]
            dist_start = float(np.hypot(*(start - last)))
            dist_end = float(np.hypot(*(end - last)))
            # 始点側が近い場合
            if dist_start < best_dist:
                best_dist = dist_start
                best_index = index
                reverse = False
            # 終点側から描いた方が近い場合は反転する
            if dist_end < best_dist:
                best_dist = dist_end
                best_index = index
                reverse = True
        chosen = remaining.pop(best_index)
        # 必要なら点列を逆順にする
        if reverse:
            chosen = chosen[::-1].copy()
        ordered.append(chosen)
        last = chosen[-1]
    return ordered


def resize_for_target(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """描画先サイズへ画像をリサイズする。"""
    # 既に同じサイズならコピーだけ返す
    if image.shape[1] == width and image.shape[0] == height:
        return image.copy()
    # 縮小時は AREA、拡大時は LINEAR を使う
    interpolation = (
        cv2.INTER_AREA
        if width < image.shape[1] or height < image.shape[0]
        else cv2.INTER_LINEAR
    )
    return cv2.resize(image, (width, height), interpolation=interpolation)


def render_preview(
    image: np.ndarray,
    params: EdgeParams,
    max_side: int = 480,
) -> tuple[np.ndarray, int]:
    """GUI 用の淵プレビューと点数を返す。"""
    # プレビュー用に長辺を制限する
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(width, height))
    preview_w = max(1, int(round(width * scale)))
    preview_h = max(1, int(round(height * scale)))
    resized = resize_for_target(image, preview_w, preview_h)
    # プレビュー解像度で輪郭を取る
    contours = extract_contours(resized, params)
    # 黒背景へ白線を描く
    canvas = np.zeros((preview_h, preview_w, 3), dtype=np.uint8)
    point_count = 0
    for contour in contours:
        point_count += len(contour)
        cv2.polylines(
            canvas,
            [contour.reshape(-1, 1, 2)],
            False,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas, point_count
