"""輪郭を画面座標へ変換し、別スレッドで高速描画する。"""

import threading
import time
from collections.abc import Callable

import numpy as np

from src.edges import EdgeParams, extract_contours, resize_for_target
from src.fill import extract_fill_strokes
from src.geometry import FitResult, Rect, fit_inside
from src.mouse import MouseController


class DrawController:
    """描画スレッドの開始・一時停止・中断を管理する。"""

    def __init__(self, mouse: MouseController) -> None:
        # マウス操作
        self.mouse = mouse
        # 状態フラグ
        self._thread: threading.Thread | None = None
        self._pause = threading.Event()
        self._stop = threading.Event()
        self._running = False
        # 進捗通知
        self.on_progress: Callable[[float], None] | None = None
        self.on_status: Callable[[str], None] | None = None
        self.on_done: Callable[[], None] | None = None

    @property
    def running(self) -> bool:
        """描画中なら True。"""
        return self._running

    def prepare_paths(
        self,
        image: np.ndarray,
        params: EdgeParams,
        region: Rect,
    ) -> tuple[list[np.ndarray], FitResult]:
        """対象範囲へ収めた輪郭とフィット結果を返す。"""
        # 元画像サイズ
        src_h, src_w = image.shape[:2]
        # 選択範囲へ縦横比維持で収める
        fitted = fit_inside(src_w, src_h, region)
        # 描画先サイズへリサイズしてから輪郭化する
        resized = resize_for_target(image, fitted.width, fitted.height)
        # 先に塗ってから線を描く
        local_fills = extract_fill_strokes(resized, params)
        local_contours = extract_contours(resized, params)
        screen_contours: list[np.ndarray] = []
        for contour in local_fills + local_contours:
            shifted = contour.copy()
            shifted[:, 0] += fitted.left
            shifted[:, 1] += fitted.top
            screen_contours.append(shifted)
        return screen_contours, fitted

    def start(self, contours: list[np.ndarray], delay: float) -> None:
        """描画スレッドを開始する。"""
        # 既に動いていれば何もしない
        if self._running:
            return
        # フラグを初期化する
        self._stop.clear()
        self._pause.set()
        self._running = True
        self.mouse.refresh_screen()
        # 別スレッドで描く
        self._thread = threading.Thread(
            target=self._run,
            args=(contours, delay),
            daemon=True,
        )
        self._thread.start()

    def toggle_pause(self) -> None:
        """描画の一時停止と再開を切り替える。"""
        # 動いていなければ無視する
        if not self._running:
            return
        if self._pause.is_set():
            # 動いているので止める
            self._pause.clear()
            self.mouse.release_all()
            self._emit_status("Paused")
        else:
            # 止まっているので再開する
            self._pause.set()
            self._emit_status("Drawing")

    def abort(self) -> None:
        """描画を中断する。"""
        # 停止フラグを立てて待ちを解除する
        self._stop.set()
        self._pause.set()
        self.mouse.release_all()

    def _emit_status(self, text: str) -> None:
        """状態文字列を通知する。"""
        if self.on_status:
            self.on_status(text)

    def _emit_progress(self, value: float) -> None:
        """進捗を通知する。"""
        if self.on_progress:
            self.on_progress(value)

    def _wait_if_paused(self) -> bool:
        """一時停止中は待ち、中断なら False を返す。"""
        while not self._pause.is_set():
            # 中断されたら抜ける
            if self._stop.is_set():
                return False
            time.sleep(0.02)
        return not self._stop.is_set()

    def _draw_line(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        delay: float,
    ) -> bool:
        """2 点間を補間しながらドラッグする。"""
        x0, y0 = start
        x1, y1 = end
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        x, y = x0, y0
        # Bresenham で欠けなく線を引く
        while True:
            if not self._wait_if_paused() or self._stop.is_set():
                return False
            self.mouse.move_to(x, y)
            # 待ちが 0 のときは最高速で次の点へ進む
            if delay > 0:
                self.mouse.pause(delay)
            if x == x1 and y == y1:
                break
            err2 = err * 2
            # X 方向へ進める
            if err2 > -dy:
                err -= dy
                x += sx
            # Y 方向へ進める
            if err2 < dx:
                err += dx
                y += sy
        return True

    def _run(self, contours: list[np.ndarray], delay: float) -> None:
        """全輪郭を順に描く。"""
        total = sum(len(contour) for contour in contours)
        drawn = 0
        self._emit_status("Drawing")
        self._emit_progress(0.0)
        try:
            for contour in contours:
                # 中断チェック
                if not self._wait_if_paused() or self._stop.is_set():
                    break
                if len(contour) < 2:
                    continue
                start = (int(contour[0][0]), int(contour[0][1]))
                # 始点へ移動してからボタンを押す
                self.mouse.move_to(*start)
                self.mouse.left_down()
                drawn += 1
                prev = start
                for point in contour[1:]:
                    current = (int(point[0]), int(point[1]))
                    if not self._draw_line(prev, current, delay):
                        break
                    prev = current
                    drawn += 1
                    if total > 0:
                        self._emit_progress(drawn / total)
                # 1 本描き終えたらボタンを離す
                self.mouse.left_up()
                if self._stop.is_set():
                    break
        finally:
            # 終了時は必ずボタンを離す
            self.mouse.release_all()
            self._running = False
            if self._stop.is_set():
                self._emit_status("Aborted")
            else:
                self._emit_progress(1.0)
                self._emit_status("Done")
            if self.on_done:
                self.on_done()
