"""クリップボードとファイルから描画用画像を読み込む。"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageGrab

# ファイル選択で受け付ける拡張子
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """PIL 画像を OpenCV の BGR 配列へ変換する。"""
    # 透過やパレットを RGB に揃える
    rgb = image.convert("RGB")
    # numpy 配列にする
    array = np.array(rgb)
    # RGB から BGR へチャンネルを入れ替える
    return array[:, :, ::-1].copy()


def load_image_file(path: str) -> np.ndarray:
    """画像ファイルを BGR 配列として読み込む。"""
    # パスを正規化する
    file_path = Path(path)
    # 拡張子が対象外なら拒否する
    if file_path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"未対応の拡張子です: {file_path.suffix}")
    # OpenCV でファイルを読む
    image = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    # 読めなければ Pillow で再試行する
    if image is None:
        with Image.open(file_path) as pil_image:
            image = pil_to_bgr(pil_image)
    # それでも失敗したら例外にする
    if image is None or image.size == 0:
        raise ValueError(f"画像を読み込めませんでした: {path}")
    return image


def load_clipboard_image() -> np.ndarray:
    """クリップボード上の画像、または画像ファイルパスを読み込む。"""
    # Windows のクリップボード内容を取得する
    grabbed = ImageGrab.grabclipboard()
    # 何も無ければ失敗
    if grabbed is None:
        raise ValueError("クリップボードに画像がありません。")
    # エクスプローラーからコピーしたファイルパスの場合
    if isinstance(grabbed, list):
        # 先頭から画像ファイルを探す
        for item in grabbed:
            suffix = Path(str(item)).suffix.lower()
            # 対応拡張子ならそのファイルを読む
            if suffix in IMAGE_SUFFIXES:
                return load_image_file(str(item))
        raise ValueError("クリップボードのファイルは画像ではありません。")
    # ビットマップ画像なら BGR へ変換する
    if isinstance(grabbed, Image.Image):
        return pil_to_bgr(grabbed)
    raise ValueError("クリップボードの内容を画像として扱えません。")
