"""全画面オーバーレイで描画範囲をドラッグ指定する。"""

import ctypes
import tkinter as tk

from src.geometry import Rect

# 仮想スクリーンのメトリクス番号
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


def virtual_screen_rect() -> Rect:
    """マルチモニタを含む仮想スクリーン矩形を返す。"""
    user32 = ctypes.windll.user32
    # 仮想デスクトップの原点とサイズを取る
    left = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    top = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    width = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    height = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    return Rect(left, top, left + width, top + height)


class RegionSelector:
    """半透明オーバーレイ上のドラッグで矩形を選ばせる。"""

    def __init__(self, parent: tk.Misc) -> None:
        # 親ウィンドウを保持する
        self.parent = parent
        # 選択結果。キャンセル時は None
        self.result: Rect | None = None
        # ドラッグ開始点
        self._start: tuple[int, int] | None = None
        # キャンバス上の矩形 ID
        self._rect_id: int | None = None

    def select(self) -> Rect | None:
        """モーダルで範囲選択し、確定した矩形を返す。"""
        # 仮想スクリーン全体を覆う
        screen = virtual_screen_rect()
        overlay = tk.Toplevel(self.parent)
        overlay.overrideredirect(True)
        overlay.attributes("-topmost", True)
        overlay.attributes("-alpha", 0.28)
        overlay.configure(bg="#101010")
        overlay.geometry(
            f"{screen.width}x{screen.height}+{screen.left}+{screen.top}"
        )
        # 描画用キャンバス
        canvas = tk.Canvas(
            overlay,
            bg="#101010",
            highlightthickness=0,
            cursor="crosshair",
        )
        canvas.pack(fill="both", expand=True)
        # 操作案内
        canvas.create_text(
            screen.width // 2,
            36,
            text="ドラッグで描画範囲を指定  /  Esc でキャンセル",
            fill="#ffffff",
            font=("Yu Gothic UI", 16),
        )

        def on_press(event: tk.Event) -> None:
            # ドラッグ開始点を画面座標で覚える
            self._start = (event.x_root, event.y_root)
            # 既存の矩形があれば消す
            if self._rect_id is not None:
                canvas.delete(self._rect_id)
            self._rect_id = canvas.create_rectangle(
                event.x,
                event.y,
                event.x,
                event.y,
                outline="#4cc3ff",
                width=2,
            )

        def on_drag(event: tk.Event) -> None:
            # 開始前の移動は無視する
            if self._start is None or self._rect_id is None:
                return
            # キャンバス座標で矩形を更新する
            start_x = self._start[0] - screen.left
            start_y = self._start[1] - screen.top
            canvas.coords(self._rect_id, start_x, start_y, event.x, event.y)

        def on_release(event: tk.Event) -> None:
            # 開始前のリリースは無視する
            if self._start is None:
                return
            rect = Rect(
                self._start[0],
                self._start[1],
                event.x_root,
                event.y_root,
            ).normalized()
            # 小さすぎる選択はやり直し
            if rect.width < 8 or rect.height < 8:
                self._start = None
                return
            self.result = rect
            overlay.destroy()

        def on_cancel(_event: tk.Event | None = None) -> None:
            # キャンセル時は結果を捨てる
            self.result = None
            overlay.destroy()

        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<ButtonRelease-1>", on_release)
        overlay.bind("<Escape>", on_cancel)
        overlay.focus_force()
        overlay.grab_set()
        # 選択が終わるまで待つ
        self.parent.wait_window(overlay)
        return self.result
