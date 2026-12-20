"""淵検出、顔強調、輪郭抽出、簡略化、プレビュー生成。"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.fill import extract_fill_strokes
from src.lineart import extract_line_map, line_model_ready, skeletonize, trace_skeleton
from src.strokes import refine_strokes

# プロジェクト直下の顔検出モデル
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "face_detection_yunet_2026may.onnx"
)
ANIME_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "anime_face_detect_v1.4_n.onnx"
)

# 検出器と Haar 分類器のキャッシュ
_YUNET: cv2.FaceDetectorYN | None = None
_ANIME_NET = None
_FACE_CASCADE = None
_EYE_CASCADE = None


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
    face_enhance: bool = True
    anime_mode: bool = True
    use_line_model: bool = True
    do_fill: bool = False
    fill_spacing: int = 4
    fill_level: int = 96
    fill_background: bool = False


def _as_bgr(image: np.ndarray) -> np.ndarray:
    """顔検出用に BGR 画像へ揃える。"""
    # すでにカラーならそのまま使う
    if image.ndim == 3:
        return image
    # グレーは 3 チャンネルへ変換する
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def _to_gray(image: np.ndarray, invert: bool) -> np.ndarray:
    """入力画像をグレースケールへ変換する。"""
    # カラーなら輝度へ落とす
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    # 必要なら明暗を反転する
    if invert:
        gray = 255 - gray
    return gray


def _expand_box(
    x: int,
    y: int,
    w: int,
    h: int,
    width: int,
    height: int,
    ratio: float = 0.18,
) -> tuple[int, int, int, int]:
    """顔枠を少し広げ、画像内へ収める。"""
    # 余白を比率で足す
    pad_x = int(round(w * ratio))
    pad_y = int(round(h * ratio))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(width, x + w + pad_x)
    bottom = min(height, y + h + pad_y)
    return left, top, max(0, right - left), max(0, bottom - top)


def _point_box(
    cx: float,
    cy: float,
    radius: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """特徴点の周囲に矩形を作る。"""
    # 画像内へ収めた矩形を返す
    return _expand_box(
        int(round(cx)) - radius,
        int(round(cy)) - radius,
        radius * 2,
        radius * 2,
        width,
        height,
        ratio=0.0,
    )


def _yunet() -> cv2.FaceDetectorYN | None:
    """YuNet 検出器を読み込んで使い回す。"""
    global _YUNET
    # モデルが無ければ使えない
    if not MODEL_PATH.is_file():
        return None
    if _YUNET is None:
        _YUNET = cv2.FaceDetectorYN.create(
            str(MODEL_PATH),
            "",
            (320, 320),
            0.65,
            0.3,
            5000,
        )
    return _YUNET


def _detect_faces_yunet(
    image: np.ndarray,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """YuNet で顔と目・口まわりの矩形を取る。"""
    detector = _yunet()
    # 検出器が無ければ空
    if detector is None:
        return [], []
    bgr = _as_bgr(image)
    height, width = bgr.shape[:2]
    detector.setInputSize((width, height))
    _ok, raw = detector.detect(bgr)
    faces: list[tuple[int, int, int, int]] = []
    details: list[tuple[int, int, int, int]] = []
    # 顔が無いときは None が返る
    if raw is None:
        return faces, details
    for row in raw:
        x, y, w, h = [int(round(v)) for v in row[:4]]
        face = _expand_box(x, y, w, h, width, height)
        faces.append(face)
        # 目と口のランドマークがあれば細部矩形を足す
        if len(row) >= 14:
            radius = max(8, int(round(min(face[2], face[3]) * 0.16)))
            details.append(_point_box(row[4], row[5], radius, width, height))
            details.append(_point_box(row[6], row[7], radius, width, height))
            mouth_r = max(10, int(round(min(face[2], face[3]) * 0.2)))
            mx = (float(row[10]) + float(row[12])) / 2.0
            my = (float(row[11]) + float(row[13])) / 2.0
            details.append(_point_box(mx, my, mouth_r, width, height))
    return faces, details


def _haar_cascade(kind: str):
    """旧 OpenCV 向け Haar 分類器を返す。"""
    global _FACE_CASCADE, _EYE_CASCADE
    # CascadeClassifier が無い環境では使わない
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return None
    if kind == "face":
        if _FACE_CASCADE is None:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            _FACE_CASCADE = cv2.CascadeClassifier(path)
        return _FACE_CASCADE
    if _EYE_CASCADE is None:
        path = cv2.data.haarcascades + "haarcascade_eye.xml"
        _EYE_CASCADE = cv2.CascadeClassifier(path)
    return _EYE_CASCADE


def _detect_faces_haar(
    gray: np.ndarray,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Haar で顔と目を検出する。"""
    cascade = _haar_cascade("face")
    # 分類器が使えない、または空なら検出しない
    if cascade is None or cascade.empty():
        return [], []
    height, width = gray.shape[:2]
    if width < 40 or height < 40:
        return [], []
    min_side = max(32, int(min(width, height) * 0.08))
    found = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_side, min_side),
    )
    faces: list[tuple[int, int, int, int]] = []
    for x, y, w, h in found:
        faces.append(_expand_box(int(x), int(y), int(w), int(h), width, height))
    eyes: list[tuple[int, int, int, int]] = []
    eye_cascade = _haar_cascade("eye")
    if eye_cascade is None or eye_cascade.empty():
        return faces, eyes
    for fx, fy, fw, fh in faces:
        roi_h = max(1, int(fh * 0.6))
        roi = gray[fy:fy + roi_h, fx:fx + fw]
        if roi.size == 0:
            continue
        min_eye = max(12, int(min(fw, fh) * 0.12))
        found_eyes = eye_cascade.detectMultiScale(
            roi,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(min_eye, min_eye),
        )
        for ex, ey, ew, eh in found_eyes:
            eyes.append(
                _expand_box(
                    fx + int(ex),
                    fy + int(ey),
                    int(ew),
                    int(eh),
                    width,
                    height,
                    ratio=0.25,
                )
            )
    return faces, eyes


def _anime_net():
    """アニメ顔検出モデルを読み込んで使い回す。"""
    global _ANIME_NET
    # モデルが無ければ使えない
    if not ANIME_MODEL_PATH.is_file():
        return None
    if _ANIME_NET is None:
        _ANIME_NET = cv2.dnn.readNetFromONNX(str(ANIME_MODEL_PATH))
    return _ANIME_NET


def _letterbox(
    image: np.ndarray,
    size: int = 640,
) -> tuple[np.ndarray, float, int, int]:
    """縦横比を保ったまま正方形へ収める。"""
    height, width = image.shape[:2]
    # 長辺が size になる倍率
    scale = min(size / height, size / width)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, scale, left, top


def _anime_detail_boxes(
    face: tuple[int, int, int, int],
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    """アニメ顔枠から目帯と口まわりの矩形を推定する。"""
    x, y, w, h = face
    eyes = _expand_box(
        x + int(w * 0.08),
        y + int(h * 0.22),
        int(w * 0.84),
        int(h * 0.32),
        width,
        height,
        ratio=0.0,
    )
    mouth = _expand_box(
        x + int(w * 0.22),
        y + int(h * 0.58),
        int(w * 0.56),
        int(h * 0.28),
        width,
        height,
        ratio=0.0,
    )
    return [eyes, mouth]


def _detect_faces_anime(
    image: np.ndarray,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """アニメ顔検出モデルで顔枠を取る。"""
    net = _anime_net()
    # モデルが無ければ空
    if net is None:
        return [], []
    bgr = _as_bgr(image)
    height, width = bgr.shape[:2]
    boxed, scale, pad_x, pad_y = _letterbox(bgr, 640)
    blob = cv2.dnn.blobFromImage(
        boxed,
        1 / 255.0,
        (640, 640),
        swapRB=True,
        crop=False,
    )
    net.setInput(blob)
    raw = net.forward()
    # (1, 5, 8400) を (8400, 5) にする
    pred = np.squeeze(raw).T
    boxes: list[list[int]] = []
    scores: list[float] = []
    for row in pred:
        score = float(row[4])
        # 低スコアは捨てる
        if score < 0.28:
            continue
        cx, cy, bw, bh = [float(v) for v in row[:4]]
        x = (cx - bw / 2.0 - pad_x) / scale
        y = (cy - bh / 2.0 - pad_y) / scale
        w = bw / scale
        h = bh / scale
        boxes.append([int(round(x)), int(round(y)), int(round(w)), int(round(h))])
        scores.append(score)
    faces: list[tuple[int, int, int, int]] = []
    details: list[tuple[int, int, int, int]] = []
    if not boxes:
        return faces, details
    indexes = cv2.dnn.NMSBoxes(boxes, scores, 0.28, 0.45)
    if indexes is None or len(indexes) == 0:
        return faces, details
    for index in np.array(indexes).reshape(-1):
        x, y, w, h = boxes[int(index)]
        face = _expand_box(x, y, w, h, width, height, ratio=0.12)
        if face[2] < 8 or face[3] < 8:
            continue
        faces.append(face)
        details.extend(_anime_detail_boxes(face, width, height))
    return faces, details


def detect_faces_and_details(
    image: np.ndarray,
    gray: np.ndarray,
    anime_mode: bool = False,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """利用可能な検出器で顔と細部矩形を返す。"""
    # アニメ向けなら専用モデルを先に使う
    if anime_mode:
        faces, details = _detect_faces_anime(image)
        if faces:
            return faces, details
    # 実写向け YuNet
    if _yunet() is not None:
        faces, details = _detect_faces_yunet(image)
        if faces or not anime_mode:
            return faces, details
    # 旧環境では Haar を使う
    return _detect_faces_haar(gray)


def _canny(gray: np.ndarray, threshold1: int, threshold2: int) -> np.ndarray:
    """ぼかし後に Canny をかける。"""
    # ノイズを少し落としてからエッジを取る
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(
        blurred,
        threshold1=max(1, int(threshold1)),
        threshold2=max(1, int(threshold2)),
    )


def _overlay_roi_edges(
    base: np.ndarray,
    gray: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    threshold1: int,
    threshold2: int,
) -> None:
    """指定矩形の内側だけ、より弱いエッジを重ねる。"""
    for x, y, w, h in boxes:
        # 空の矩形は飛ばす
        if w <= 1 or h <= 1:
            continue
        roi = gray[y:y + h, x:x + w]
        if roi.size == 0:
            continue
        local = _canny(roi, threshold1, threshold2)
        base[y:y + h, x:x + w] = cv2.bitwise_or(base[y:y + h, x:x + w], local)


def _anime_line_map(gray: np.ndarray, params: EdgeParams) -> np.ndarray:
    """アニメ塗りから主線と細い線を取り出す。"""
    # 平坦な塗りを均し、線は残す
    smooth = cv2.bilateralFilter(gray, 7, 45, 45)
    blur = cv2.GaussianBlur(smooth, (0, 0), 1.8)
    # 周囲より暗い画素を主線候補にする
    ink = cv2.subtract(blur, smooth)
    ink_th = max(4, int(round(params.threshold1 * 0.28)))
    _, ink_bin = cv2.threshold(ink, ink_th, 255, cv2.THRESH_BINARY)
    # 局所的な細い線を拾う
    block = 15 if min(gray.shape[:2]) >= 32 else 9
    adapt = cv2.adaptiveThreshold(
        smooth,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        5,
    )
    # 輪郭も足して欠けを減らす
    edges = _canny(
        smooth,
        max(1, int(params.threshold1 * 0.7)),
        max(2, int(params.threshold2 * 0.7)),
    )
    kernel = np.ones((2, 2), dtype=np.uint8)
    # 適応的閾値は主線の近くだけ残し、塗りのノイズを抑える
    adapt = cv2.bitwise_and(adapt, cv2.dilate(ink_bin, kernel, iterations=1))
    combined = cv2.bitwise_or(ink_bin, adapt)
    combined = cv2.bitwise_or(combined, edges)
    # 点ノイズを落とす
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    return _drop_small_components(combined, min_size=6)


def to_binary_map(
    image: np.ndarray,
    params: EdgeParams,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """入力画像を描画対象の二値マップへ変換する。"""
    gray = _to_gray(image, params.invert)
    faces: list[tuple[int, int, int, int]] = []
    details: list[tuple[int, int, int, int]] = []
    detect_gray = _to_gray(image, False)
    # 顔強調時はコントラストを上げて細い線を拾いやすくする
    if params.face_enhance or params.anime_mode:
        clip = 2.0 if params.anime_mode else 2.4
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    if params.face_enhance:
        faces, details = detect_faces_and_details(
            image,
            detect_gray,
            anime_mode=params.anime_mode,
        )
    # 淵検出が有効なら線マップを作る
    if params.do_edge:
        if params.anime_mode:
            binary = _anime_line_map(gray, params)
        else:
            th1 = int(params.threshold1)
            th2 = int(params.threshold2)
            # 顔が見つからない絵柄でも、強調オンなら少し感度を上げる
            if params.face_enhance and not faces:
                th1 = max(1, int(th1 * 0.75))
                th2 = max(th1 + 1, int(th2 * 0.75))
            binary = _canny(gray, th1, th2)
        if params.face_enhance and faces:
            # 顔の内側は弱い線も残す
            _overlay_roi_edges(
                binary,
                gray,
                faces,
                max(1, int(params.threshold1 * 0.4)),
                max(2, int(params.threshold2 * 0.45)),
            )
            # 目と口の内側はさらに拾う
            _overlay_roi_edges(
                binary,
                gray,
                details,
                max(1, int(params.threshold1 * 0.28)),
                max(2, int(params.threshold2 * 0.32)),
            )
        return binary, faces
    # 淵検出しない場合は暗い線を残す
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary, faces


def _drop_small_components(binary: np.ndarray, min_size: int) -> np.ndarray:
    """小さすぎる連結成分を落とす。"""
    # 成分が無ければそのまま返す
    if binary.size == 0:
        return binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    for index in range(1, count):
        # 面積が足りない点ノイズは捨てる
        if stats[index, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == index] = 255
    return cleaned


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


def _contour_in_faces(
    points: np.ndarray,
    faces: list[tuple[int, int, int, int]],
) -> bool:
    """輪郭の重心が顔矩形の内側なら True。"""
    # 顔が無ければ対象外
    if not faces or len(points) == 0:
        return False
    cx = float(np.mean(points[:, 0]))
    cy = float(np.mean(points[:, 1]))
    for x, y, w, h in faces:
        if x <= cx <= x + w and y <= cy <= y + h:
            return True
    return False


def _raw_paths(image: np.ndarray, params: EdgeParams) -> tuple[list[np.ndarray], list]:
    """描画用の生パスと顔枠を返す。"""
    faces: list[tuple[int, int, int, int]] = []
    # 線画モデルが使えるときは中心線を辿る
    if params.use_line_model and params.do_edge and line_model_ready(params.anime_mode):
        binary = extract_line_map(image, params.anime_mode, params.threshold2)
        if binary is not None:
            if params.face_enhance:
                detect_gray = _to_gray(image, False)
                faces, _details = detect_faces_and_details(
                    image,
                    detect_gray,
                    anime_mode=params.anime_mode,
                )
            skeleton = skeletonize(binary)
            return trace_skeleton(skeleton), faces
    # 従来の淵検出
    binary, faces = to_binary_map(image, params)
    found, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    raw_paths = [item.reshape(-1, 2) for item in found]
    return raw_paths, faces


def extract_contours(
    image: np.ndarray,
    params: EdgeParams,
) -> list[np.ndarray]:
    """二値マップから描画用の折れ線リストを作る。"""
    # 生パスと顔枠を取る
    raw_paths, faces = _raw_paths(image, params)
    contours: list[np.ndarray] = []
    # 各輪郭を簡略化して短いものを捨てる
    for raw in raw_paths:
        # 点列を (N, 2) として扱う
        points = raw.reshape(-1, 2)
        # 短すぎる輪郭はノイズとして捨てる
        if len(points) < 2:
            continue
        in_face = params.face_enhance and _contour_in_faces(points, faces)
        # 顔の中は短い線も残す
        min_length = float(params.min_path_length)
        simplify = float(params.simplify)
        min_step = float(params.min_step)
        if params.use_line_model:
            min_length = max(2.0, min_length * 0.35)
            simplify = max(0.2, simplify * 0.45)
            min_step = max(1.0, min_step * 0.65)
        elif in_face:
            min_length = max(3.0, min_length * 0.45)
            simplify = max(0.4, simplify * 0.55)
            min_step = max(1.0, min_step * 0.7)
        elif params.anime_mode:
            min_length = max(3.0, min_length * 0.55)
            simplify = max(0.4, simplify * 0.7)
            min_step = max(1.0, min_step * 0.8)
        elif params.face_enhance and not faces:
            min_length = max(4.0, min_length * 0.7)
        if _contour_length(points) < min_length:
            continue
        # 折れ線を簡略化する
        if simplify > 0:
            approx = cv2.approxPolyDP(
                points.reshape(-1, 1, 2),
                simplify,
                False,
            )
            points = approx.reshape(-1, 2)
        # 近接点を間引く
        points = _decimate(points, min_step)
        # 間引き後も 2 点未満なら捨てる
        if len(points) < 2:
            continue
        contours.append(points.astype(np.int32))
    # 線画モデル利用時は断片をつないで滑らかにする
    if params.use_line_model:
        contours = refine_strokes(contours)
    # 近い輪郭から描く順へ並べ替える
    return sort_contours_nearest(contours)


def sort_contours_nearest(contours: list[np.ndarray]) -> list[np.ndarray]:
    """移動距離が短くなるよう、近い輪郭から並べる。"""
    # 空ならそのまま返す
    if not contours:
        return []
    unused = np.ones(len(contours), dtype=bool)
    ordered: list[np.ndarray] = []
    # 始点は原点付近から探す
    last = np.array([0.0, 0.0], dtype=np.float32)
    starts = np.array([contour[0] for contour in contours], dtype=np.float32)
    ends = np.array([contour[-1] for contour in contours], dtype=np.float32)
    for _ in range(len(contours)):
        # 未使用の始点・終点から最も近いものを選ぶ
        start_dist = np.hypot(starts[:, 0] - last[0], starts[:, 1] - last[1])
        end_dist = np.hypot(ends[:, 0] - last[0], ends[:, 1] - last[1])
        start_dist[~unused] = np.inf
        end_dist[~unused] = np.inf
        best_start = int(np.argmin(start_dist))
        best_end = int(np.argmin(end_dist))
        reverse = bool(end_dist[best_end] < start_dist[best_start])
        best_index = best_end if reverse else best_start
        unused[best_index] = False
        chosen = contours[best_index]
        # 必要なら点列を逆順にする
        if reverse:
            chosen = chosen[::-1].copy()
        ordered.append(chosen)
        last = chosen[-1].astype(np.float32)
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
) -> tuple[np.ndarray, int, int]:
    """GUI 用の淵プレビュー、点数、顔件数を返す。"""
    # プレビュー用に長辺を制限する
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(width, height))
    preview_w = max(1, int(round(width * scale)))
    preview_h = max(1, int(round(height * scale)))
    resized = resize_for_target(image, preview_w, preview_h)
    # プレビュー解像度で輪郭を取る
    contours = extract_contours(resized, params)
    fill_strokes = extract_fill_strokes(resized, params)
    faces: list[tuple[int, int, int, int]] = []
    # 強調時は検出した顔枠をプレビューへ出す
    if params.face_enhance:
        detect_gray = _to_gray(resized, False)
        faces, _details = detect_faces_and_details(
            resized,
            detect_gray,
            anime_mode=params.anime_mode,
        )
    # 黒背景へ白線を描く
    canvas = np.zeros((preview_h, preview_w, 3), dtype=np.uint8)
    point_count = 0
    # 塗りは灰色、線は白で出す
    for stroke in fill_strokes:
        point_count += len(stroke)
        cv2.polylines(
            canvas,
            [stroke.reshape(-1, 1, 2)],
            False,
            (140, 140, 140),
            1,
            cv2.LINE_AA,
        )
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
    # 検出した顔枠をプレビューへ重ねる
    for x, y, w, h in faces:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 180, 80), 1)
    return canvas, point_count, len(faces)
