"""線画モデル推論と、中心線の折れ線化。"""

from pathlib import Path

import cv2
import numpy as np

# アニメ向け / 実写向けの線画モデル
ANIME_LINE_MODEL = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "informative_drawings_anime_fp32.onnx"
)
CONTOUR_LINE_MODEL = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "informative_drawings_contour_fp32.onnx"
)

# 読み込み済みネット
_LINE_NETS: dict[str, cv2.dnn.Net] = {}

# 8 近傍
_NEIGHBORS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def line_model_path(anime_mode: bool) -> Path:
    """モードに応じた線画モデルパスを返す。"""
    # アニメなら anime、それ以外は contour
    return ANIME_LINE_MODEL if anime_mode else CONTOUR_LINE_MODEL


def line_model_ready(anime_mode: bool) -> bool:
    """線画モデルが使えるなら True。"""
    return line_model_path(anime_mode).is_file()


def _line_net(anime_mode: bool) -> cv2.dnn.Net | None:
    """線画モデルを読み込んで使い回す。"""
    path = line_model_path(anime_mode)
    # ファイルが無ければ使えない
    if not path.is_file():
        return None
    key = str(path)
    if key not in _LINE_NETS:
        _LINE_NETS[key] = cv2.dnn.readNetFromONNX(key)
    return _LINE_NETS[key]


def _as_bgr(image: np.ndarray) -> np.ndarray:
    """推論用に BGR へ揃える。"""
    # カラーならそのまま
    if image.ndim == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def _fit_infer_size(height: int, width: int, max_side: int = 768) -> tuple[int, int]:
    """推論サイズを 8 の倍数へ揃える。"""
    scale = min(1.0, max_side / max(height, width))
    infer_h = max(8, int(round(height * scale)) // 8 * 8)
    infer_w = max(8, int(round(width * scale)) // 8 * 8)
    return infer_h, infer_w


def extract_line_map(
    image: np.ndarray,
    anime_mode: bool,
    darkness: int,
) -> np.ndarray | None:
    """線画モデルで暗い線の二値マップを作る。失敗時は None。"""
    net = _line_net(anime_mode)
    # モデルが無ければ呼び出し側で従来処理へ戻す
    if net is None:
        return None
    bgr = _as_bgr(image)
    height, width = bgr.shape[:2]
    infer_h, infer_w = _fit_infer_size(height, width)
    resized = cv2.resize(bgr, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
    # RGB 0-1 の NCHW にする
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(rgb, (2, 0, 1))[None, ...]
    net.setInput(blob)
    pred = net.forward()
    line = np.squeeze(pred).astype(np.float32)
    # 元サイズへ戻す
    if line.shape[0] != height or line.shape[1] != width:
        line = cv2.resize(line, (width, height), interpolation=cv2.INTER_LINEAR)
    # 閾値が高いほど線を少なくする
    cutoff = min(0.92, max(0.28, 0.35 + float(darkness) / 400.0))
    binary = np.where(line < cutoff, 255, 0).astype(np.uint8)
    return binary


def skeletonize(binary: np.ndarray) -> np.ndarray:
    """二値線を 1px の中心線へ細める。"""
    img = (binary > 0).astype(np.uint8)
    changed = True
    # Zhang-Suen で繰り返し細める
    while changed:
        changed = False
        for step in (0, 1):
            marked = np.zeros_like(img)
            ys, xs = np.where(img == 1)
            for y, x in zip(ys.tolist(), xs.tolist()):
                p2 = img[y - 1, x] if y > 0 else 0
                p3 = img[y - 1, x + 1] if y > 0 and x + 1 < img.shape[1] else 0
                p4 = img[y, x + 1] if x + 1 < img.shape[1] else 0
                p5 = img[y + 1, x + 1] if y + 1 < img.shape[0] and x + 1 < img.shape[1] else 0
                p6 = img[y + 1, x] if y + 1 < img.shape[0] else 0
                p7 = img[y + 1, x - 1] if y + 1 < img.shape[0] and x > 0 else 0
                p8 = img[y, x - 1] if x > 0 else 0
                p9 = img[y - 1, x - 1] if y > 0 and x > 0 else 0
                neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
                count = int(sum(neighbors))
                # 端点や塊は残す
                if count < 2 or count > 6:
                    continue
                transitions = 0
                seq = neighbors + (p2,)
                for index in range(8):
                    if seq[index] == 0 and seq[index + 1] == 1:
                        transitions += 1
                if transitions != 1:
                    continue
                if step == 0:
                    if p2 * p4 * p6 != 0:
                        continue
                    if p4 * p6 * p8 != 0:
                        continue
                else:
                    if p2 * p4 * p8 != 0:
                        continue
                    if p2 * p6 * p8 != 0:
                        continue
                marked[y, x] = 1
            if np.any(marked):
                img[marked == 1] = 0
                changed = True
    return (img * 255).astype(np.uint8)


def _degree_map(skel: np.ndarray) -> np.ndarray:
    """各画素の 8 近傍本数を返す。"""
    mask = (skel > 0).astype(np.uint8)
    kernel = np.array(
        [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
        dtype=np.uint8,
    )
    return cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)


def _neighbors_of(skel: np.ndarray, y: int, x: int) -> list[tuple[int, int]]:
    """指定画素の白い近傍を返す。"""
    height, width = skel.shape[:2]
    found: list[tuple[int, int]] = []
    for dy, dx in _NEIGHBORS:
        ny = y + dy
        nx = x + dx
        if 0 <= ny < height and 0 <= nx < width and skel[ny, nx] > 0:
            found.append((ny, nx))
    return found


def trace_skeleton(skel: np.ndarray) -> list[np.ndarray]:
    """中心線を描画用の折れ線へ分解する。"""
    if skel.size == 0 or cv2.countNonZero(skel) == 0:
        return []
    unused = skel > 0
    paths: list[np.ndarray] = []
    ys, xs = np.where(unused)
    # 端点から先に辿ると長い線になりやすい
    degrees = _degree_map(skel)
    order = sorted(
        zip(ys.tolist(), xs.tolist()),
        key=lambda pt: int(degrees[pt[0], pt[1]]),
    )
    for y, x in order:
        # 使用済みなら次へ
        if not unused[y, x]:
            continue
        path = [[x, y]]
        unused[y, x] = False
        current_y, current_x = y, x
        prev_dy, prev_dx = 0, 0
        while True:
            candidates = []
            for dy, dx in _NEIGHBORS:
                ny = current_y + dy
                nx = current_x + dx
                if (
                    0 <= ny < skel.shape[0]
                    and 0 <= nx < skel.shape[1]
                    and unused[ny, nx]
                ):
                    # 直前の進行方向に近い候補を優先する
                    score = dy * prev_dy + dx * prev_dx
                    candidates.append((score, ny, nx, dy, dx))
            if not candidates:
                break
            candidates.sort(reverse=True)
            _score, ny, nx, dy, dx = candidates[0]
            unused[ny, nx] = False
            path.append([nx, ny])
            current_y, current_x = ny, nx
            prev_dy, prev_dx = dy, dx
        if len(path) >= 2:
            paths.append(np.asarray(path, dtype=np.int32))
    return paths
