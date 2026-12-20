"""Windows 向けの高速マウス操作。"""

import ctypes
import time

# SendInput 用の定数
INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

# 仮想スクリーンのメトリクス番号
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# ポインタサイズに合わせた ULONG_PTR
ULONG_PTR = (
    ctypes.c_ulonglong
    if ctypes.sizeof(ctypes.c_void_p) == 8
    else ctypes.c_ulong
)


class MOUSEINPUT(ctypes.Structure):
    """SendInput のマウス入力構造体。"""

    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]


class INPUTUNION(ctypes.Union):
    """SendInput の共用体。"""

    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    """SendInput の入力構造体。"""

    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", INPUTUNION),
    ]


def enable_dpi_awareness() -> None:
    """DPI スケール差で座標がずれないようにする。"""
    try:
        # Per-Monitor V2 を優先する
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        # 古い Windows 向けのフォールバック
        ctypes.windll.user32.SetProcessDPIAware()


class MouseController:
    """絶対座標でマウスを動かし、ボタンを操作する。"""

    def __init__(self) -> None:
        # DirectInput 互換モード。初期値は通常の SendInput
        self.use_direct = False
        # 左ボタンが押されているか
        self._left_down = False
        # 仮想スクリーン情報を更新する
        self.refresh_screen()

    def refresh_screen(self) -> None:
        """仮想スクリーンの原点とサイズを取り直す。"""
        user32 = ctypes.windll.user32
        # マルチモニタを含む範囲を覚える
        self.screen_left = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        self.screen_top = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        self.screen_width = max(1, int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
        self.screen_height = max(
            1,
            int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)),
        )

    def _to_absolute(self, x: int, y: int) -> tuple[int, int]:
        """画面座標を SendInput の 0-65535 座標へ変換する。"""
        # 仮想デスクトップ内の相対位置を求める
        rel_x = x - self.screen_left
        rel_y = y - self.screen_top
        # 0-65535 へ正規化する
        abs_x = int(rel_x * 65535 / max(self.screen_width - 1, 1))
        abs_y = int(rel_y * 65535 / max(self.screen_height - 1, 1))
        return abs_x, abs_y

    def _send(self, flags: int, dx: int = 0, dy: int = 0) -> None:
        """SendInput でマウスイベントを 1 件送る。"""
        # 入力構造体を組み立てる
        event = INPUT()
        event.type = INPUT_MOUSE
        event.union.mi = MOUSEINPUT(dx, dy, 0, flags, 0, 0)
        # OS へ送る
        ctypes.windll.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT))

    def move_to(self, x: int, y: int) -> None:
        """指定した画面座標へカーソルを移動する。"""
        # DirectInput 指定時は pydirectinput を使う
        if self.use_direct:
            import pydirectinput

            pydirectinput.PAUSE = 0
            pydirectinput.moveTo(int(x), int(y))
            return
        abs_x, abs_y = self._to_absolute(int(x), int(y))
        flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        self._send(flags, abs_x, abs_y)

    def left_down(self) -> None:
        """左ボタンを押す。"""
        # 既に押していれば何もしない
        if self._left_down:
            return
        if self.use_direct:
            import pydirectinput

            pydirectinput.PAUSE = 0
            pydirectinput.mouseDown()
        else:
            self._send(MOUSEEVENTF_LEFTDOWN)
        self._left_down = True

    def left_up(self) -> None:
        """左ボタンを離す。"""
        # 押していなければ何もしない
        if not self._left_down:
            return
        if self.use_direct:
            import pydirectinput

            pydirectinput.PAUSE = 0
            pydirectinput.mouseUp()
        else:
            self._send(MOUSEEVENTF_LEFTUP)
        self._left_down = False

    def release_all(self) -> None:
        """中断時にボタンを確実に離す。"""
        # 押しっぱなしを防ぐ
        self.left_up()

    def pause(self, seconds: float) -> None:
        """描画速度調整用の短い待ち。"""
        # 0 以下なら待たない
        if seconds <= 0:
            return
        # Windows の sleep は短い待ちが粗いので、2ms 未満はビジーループする
        if seconds < 0.002:
            end = time.perf_counter() + seconds
            while time.perf_counter() < end:
                pass
            return
        time.sleep(seconds)
