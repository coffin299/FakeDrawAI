"""塗りつぶし用のマスク生成とハッチング。"""

import cv2
import numpy as np

from src.lineart import extract_line_map, line_model_ready


def _gray(image: np.ndarray, invert: bool) -> np.ndarray:
    """塗り判定用のグレースケールを作る。"""
    # カラーなら輝度へ落とす
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    # 必要なら明暗を反転する
    if invert:
        gray = 255 - gray
    return gray


def build_fill_mask(image: np.ndarray, params) -> np.ndarray:
    """塗り対象の二値マスクを作る。"""
    gray = _gray(image, params.invert)
    height, width = gray.shape[:2]
    # 背景以外を塗るか、暗い部分だけ塗るか
    if params.fill_background:
        mask = np.where(gray < 245, 255, 0).astype(np.uint8)
    else:
        mask = np.where(gray <= int(params.fill_level), 255, 0).astype(np.uint8)
    # 細い線だけが残らないよう、少しつなげる
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # 線画がある場合は線上を塗りから外し、輪郭を残す
    if params.use_line_model and line_model_ready(params.anime_mode):
        lines = extract_line_map(image, params.anime_mode, params.threshold2)
        if lines is not None:
            thick = cv2.dilate(lines, kernel, iterations=1)
            mask[thick > 0] = 0
    # 小さすぎる点は捨てる
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros((height, width), dtype=np.uint8)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= 18:
            cleaned[labels == index] = 255
    return cleaned


def hatch_fill(mask: np.ndarray, spacing: int) -> list[np.ndarray]:
    """マスクを往復ハッチングのストロークへ変換する。"""
    gap = max(2, int(spacing))
    height, width = mask.shape[:2]
    strokes: list[np.ndarray] = []
    reverse = False
    for y in range(0, height, gap):
        row = mask[y] > 0
        x = 0
        runs: list[tuple[int, int]] = []
        while x < width:
            # 塗りの開始位置まで進める
            while x < width and not row[x]:
                x += 1
            if x >= width:
                break
            start = x
            while x < width and row[x]:
                x += 1
            end = x - 1
            # 短すぎる区間は飛ばす
            if end - start >= 1:
                runs.append((start, end))
        if reverse:
            runs.reverse()
        for start, end in runs:
            if reverse:
                strokes.append(
                    np.asarray([[end, y], [start, y]], dtype=np.int32)
                )
            else:
                strokes.append(
                    np.asarray([[start, y], [end, y]], dtype=np.int32)
                )
        reverse = not reverse
    return strokes


def extract_fill_strokes(
    image: np.ndarray,
    params,
) -> list[np.ndarray]:
    """画像から塗りつぶしストロークを作る。"""
    # 塗りオフなら空
    if not params.do_fill:
        return []
    mask = build_fill_mask(image, params)
    return hatch_fill(mask, params.fill_spacing)
