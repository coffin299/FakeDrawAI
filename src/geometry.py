"""描画範囲への縦横比維持フィットと座標変換。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
    """画面上の矩形。right / bottom は含まない。"""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        """矩形の幅を返す。"""
        # 右端から左端を引く
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        """矩形の高さを返す。"""
        # 下端から上端を引く
        return max(0, self.bottom - self.top)

    def normalized(self) -> "Rect":
        """ドラッグ方向に依らず左上・右下を揃える。"""
        # 左右を入れ替えて正規化する
        left = min(self.left, self.right)
        right = max(self.left, self.right)
        # 上下を入れ替えて正規化する
        top = min(self.top, self.bottom)
        bottom = max(self.top, self.bottom)
        return Rect(left, top, right, bottom)


@dataclass(frozen=True)
class FitResult:
    """選択範囲内に収めた描画矩形。"""

    left: int
    top: int
    width: int
    height: int


def fit_inside(src_width: int, src_height: int, dest: Rect) -> FitResult:
    """元画像を選択範囲へ、はみ出さず中央配置で収める。"""
    # 範囲を正規化する
    box = dest.normalized()
    # 極端に小さい範囲は拒否する
    if box.width < 8 or box.height < 8:
        raise ValueError("描画範囲が小さすぎます。")
    # 画像サイズが不正なら拒否する
    if src_width <= 0 or src_height <= 0:
        raise ValueError("画像サイズが不正です。")
    # 縦横比を保ったまま収まる倍率を求める
    scale = min(box.width / src_width, box.height / src_height)
    # 最低 1px は確保する
    fit_w = max(1, int(round(src_width * scale)))
    fit_h = max(1, int(round(src_height * scale)))
    # 範囲を超えないようクリップする
    fit_w = min(fit_w, box.width)
    fit_h = min(fit_h, box.height)
    # 余白を半分ずつ振って中央へ置く
    left = box.left + (box.width - fit_w) // 2
    top = box.top + (box.height - fit_h) // 2
    return FitResult(left, top, fit_w, fit_h)
