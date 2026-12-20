"""FakeDrawAI の操作画面。"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk
from pynput import keyboard

from src.clipboard import load_clipboard_image, load_image_file
from src.drawer import DrawController
from src.edges import EdgeParams, render_preview
from src.geometry import Rect
from src.mouse import MouseController, enable_dpi_awareness
from src.overlay import RegionSelector

# 画面の配色
BG = "#1e1e1e"
FG = "#f0f0f0"
ACCENT = "#3a3a3a"
PREVIEW_BG = "#111111"


class FakeDrawApp:
    """クリップボード画像の淵をマウスで描く GUI。"""

    def __init__(self) -> None:
        # DPI 差で座標がずれないようにする
        enable_dpi_awareness()
        # 本体ウィンドウ
        self.root = tk.Tk()
        self.root.title("FakeDrawAI")
        self.root.configure(bg=BG)
        self.root.geometry("980x900")
        self.root.minsize(860, 800)
        # 画像と範囲
        self.image: np.ndarray | None = None
        self.region: Rect | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        # マウスと描画制御
        self.mouse = MouseController()
        self.drawer = DrawController(self.mouse)
        self.drawer.on_progress = self._on_progress
        self.drawer.on_status = self._on_status
        self.drawer.on_done = self._on_done
        # ホットキー監視
        self.hotkeys: keyboard.GlobalHotKeys | None = None
        self._build()
        self._bind_hotkeys()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build(self) -> None:
        """ウィジェットを配置する。"""
        # 左右 2 カラム
        left = tk.Frame(self.root, bg=BG, padx=12, pady=12)
        left.pack(side="left", fill="y")
        right = tk.Frame(self.root, bg=BG, padx=12, pady=12)
        right.pack(side="right", fill="both", expand=True)

        self._add_button(left, "クリップボードから読込", self.load_clipboard)
        self._add_button(left, "ファイルから読込", self.load_file)
        self._add_button(left, "描画範囲をドラッグ指定", self.select_region)
        self._add_button(left, "描画をキャンセル", self.abort_drawing)

        self.region_label = tk.Label(
            left,
            text="範囲: 未指定",
            bg=BG,
            fg=FG,
            anchor="w",
        )
        self.region_label.pack(fill="x", pady=(4, 10))

        # 淵検出
        self.edge_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            left,
            text="淵検出",
            variable=self.edge_var,
            command=self.refresh_preview,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w")

        self.invert_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            left,
            text="反転",
            variable=self.invert_var,
            command=self.refresh_preview,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w")

        self.face_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            left,
            text="顔強調",
            variable=self.face_var,
            command=self.refresh_preview,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w")

        self.anime_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            left,
            text="アニメ向け",
            variable=self.anime_var,
            command=self.refresh_preview,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w")

        self.line_model_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            left,
            text="線画モデル",
            variable=self.line_model_var,
            command=self.refresh_preview,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w")

        self.fill_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            left,
            text="塗りつぶし",
            variable=self.fill_var,
            command=self.refresh_preview,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w")

        self.fill_bg_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            left,
            text="背景以外を塗る",
            variable=self.fill_bg_var,
            command=self.refresh_preview,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w")

        self.direct_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            left,
            text="DirectInput",
            variable=self.direct_var,
            command=self._apply_direct,
            bg=BG,
            fg=FG,
            selectcolor=ACCENT,
            activebackground=BG,
            activeforeground=FG,
        ).pack(anchor="w", pady=(0, 8))

        self.th1 = self._add_scale(left, "Canny 閾値 1", 1, 255, 30)
        self.th2 = self._add_scale(left, "Canny 閾値 2", 1, 255, 120)
        self.min_len = self._add_scale(left, "最短パス長", 2, 40, 8)
        self.simplify = self._add_scale(left, "簡略化", 0, 8, 0.6, 0.1)
        self.fill_level = self._add_scale(left, "塗りつぶしの濃さ", 16, 220, 96)
        self.fill_spacing = self._add_scale(left, "塗りの間隔", 2, 12, 4)
        self.speed = self._add_scale(
            left,
            "描画速度",
            1,
            100,
            20,
            refresh_preview=False,
        )

        self.status_label = tk.Label(
            left,
            text="待機中  |  開始: Scroll Lock  |  中断: Esc / キャンセル",
            bg=BG,
            fg=FG,
            wraplength=280,
            justify="left",
        )
        self.status_label.pack(fill="x", pady=(12, 4))

        self.progress = ttk.Progressbar(left, maximum=100)
        self.progress.pack(fill="x", pady=(0, 4))
        self.progress_label = tk.Label(left, text="0.0%", bg=BG, fg=FG)
        self.progress_label.pack(anchor="w")
        self.point_label = tk.Label(left, text="点数: 0", bg=BG, fg=FG)
        self.point_label.pack(anchor="w", pady=(4, 0))
        self.face_label = tk.Label(left, text="顔: 0", bg=BG, fg=FG)
        self.face_label.pack(anchor="w")

        tk.Label(
            right,
            text="プレビュー（白い線が描画対象）",
            bg=BG,
            fg=FG,
        ).pack(anchor="w")
        self.preview_label = tk.Label(right, bg=PREVIEW_BG)
        self.preview_label.pack(fill="both", expand=True, pady=(8, 0))

    def _add_button(self, parent: tk.Misc, text: str, command) -> None:
        """共通スタイルのボタンを追加する。"""
        tk.Button(
            parent,
            text=text,
            command=command,
            bg=ACCENT,
            fg=FG,
            activebackground="#505050",
            activeforeground=FG,
            relief="flat",
            padx=8,
            pady=6,
        ).pack(fill="x", pady=3)

    def _add_scale(
        self,
        parent: tk.Misc,
        label: str,
        minimum: float,
        maximum: float,
        initial: float,
        resolution: float = 1.0,
        refresh_preview: bool = True,
    ) -> tk.DoubleVar:
        """ラベル付きスライダーを追加する。"""
        tk.Label(parent, text=label, bg=BG, fg=FG, anchor="w").pack(fill="x")
        var = tk.DoubleVar(value=initial)
        # 速度変更ではプレビューを再計算しない
        command = (lambda _value: self.refresh_preview()) if refresh_preview else None
        scale = tk.Scale(
            parent,
            from_=minimum,
            to=maximum,
            resolution=resolution,
            orient="horizontal",
            variable=var,
            command=command,
            bg=BG,
            fg=FG,
            highlightthickness=0,
            troughcolor=ACCENT,
        )
        scale.pack(fill="x", pady=(0, 6))
        return var

    def current_params(self) -> EdgeParams:
        """GUI の値から輪郭設定を作る。"""
        return EdgeParams(
            do_edge=bool(self.edge_var.get()),
            invert=bool(self.invert_var.get()),
            threshold1=int(self.th1.get()),
            threshold2=int(self.th2.get()),
            min_path_length=int(self.min_len.get()),
            simplify=float(self.simplify.get()),
            face_enhance=bool(self.face_var.get()),
            anime_mode=bool(self.anime_var.get()),
            use_line_model=bool(self.line_model_var.get()),
            do_fill=bool(self.fill_var.get()),
            fill_spacing=int(self.fill_spacing.get()),
            fill_level=int(self.fill_level.get()),
            fill_background=bool(self.fill_bg_var.get()),
        )

    def _apply_direct(self) -> None:
        """DirectInput 切替を反映する。"""
        self.mouse.use_direct = bool(self.direct_var.get())

    def load_clipboard(self) -> None:
        """クリップボード画像を読み込む。"""
        try:
            self.image = load_clipboard_image()
        except ValueError as exc:
            messagebox.showerror("FakeDrawAI", str(exc))
            return
        self.refresh_preview()
        self.status_label.configure(text="クリップボード画像を読み込みました")

    def load_file(self) -> None:
        """ファイルダイアログから画像を読み込む。"""
        path = filedialog.askopenfilename(
            title="画像を選択",
            filetypes=[
                ("画像", "*.png;*.jpg;*.jpeg;*.bmp;*.webp;*.tif;*.tiff"),
                ("すべて", "*.*"),
            ],
        )
        # キャンセルなら何もしない
        if not path:
            return
        try:
            self.image = load_image_file(path)
        except ValueError as extra:
            messagebox.showerror("FakeDrawAI", str(extra))
            return
        self.refresh_preview()
        self.status_label.configure(text="ファイル画像を読み込みました")

    def select_region(self) -> None:
        """オーバーレイで描画範囲を指定する。"""
        # オーバーレイが前面を覆うので本体はそのままにする
        selected = RegionSelector(self.root).select()
        # キャンセルなら既存範囲を維持する
        if selected is None:
            return
        self.region = selected
        self.region_label.configure(
            text=(
                f"範囲: {selected.width} x {selected.height}  "
                f"({selected.left}, {selected.top})"
            )
        )
        self.status_label.configure(text="描画範囲を設定しました")

    def refresh_preview(self) -> None:
        """淵プレビューを更新する。"""
        # 画像が無ければ何もしない
        if self.image is None:
            return
        preview, point_count, face_count = render_preview(
            self.image,
            self.current_params(),
        )
        rgb = preview[:, :, ::-1]
        pil_image = Image.fromarray(rgb)
        self.preview_photo = ImageTk.PhotoImage(pil_image)
        self.preview_label.configure(image=self.preview_photo)
        self.point_label.configure(text=f"点数: {point_count}")
        self.face_label.configure(text=f"顔: {face_count}")

    def _delay_from_speed(self) -> float:
        """速度スライダーを点間隔秒へ変換する。"""
        speed = min(100.0, max(1.0, float(self.speed.get())))
        # 最高速では待ちを入れない
        if speed >= 100.0:
            return 0.0
        # 速度 1 で約 12ms、速度が上がるほど待ちを短くする
        return 0.012 / speed

    def start_or_pause(self) -> None:
        """Scroll Lock で開始、または一時停止を切り替える。"""
        # 描画中なら一時停止トグル
        if self.drawer.running:
            self.drawer.toggle_pause()
            return
        # 画像未読込
        if self.image is None:
            self.status_label.configure(text="先に画像を読み込んでください")
            return
        # 範囲未指定
        if self.region is None:
            self.status_label.configure(text="先に描画範囲を指定してください")
            return
        try:
            contours, _fitted = self.drawer.prepare_paths(
                self.image,
                self.current_params(),
                self.region,
            )
        except ValueError as extra:
            self.status_label.configure(text=str(extra))
            return
        # 線も塗りも無い
        if not contours:
            self.status_label.configure(text="描画できる線や塗りが見つかりません")
            return
        self.progress["value"] = 0
        self.drawer.start(contours, self._delay_from_speed())

    def abort_drawing(self) -> None:
        """描画をキャンセルする。"""
        # 描画中でなければ案内だけ出す
        if not self.drawer.running:
            self.status_label.configure(text="描画は実行されていません")
            return
        self.drawer.abort()

    def _bind_hotkeys(self) -> None:
        """グローバルホットキーを登録する。"""
        # 既存リスナーがあれば止める
        if self.hotkeys is not None:
            self.hotkeys.stop()
        self.hotkeys = keyboard.GlobalHotKeys(
            {
                "<scroll_lock>": self._hotkey_start,
                "<esc>": self._hotkey_abort,
            }
        )
        self.hotkeys.start()

    def _hotkey_start(self) -> None:
        """ホットキースレッドから GUI スレッドへ開始処理を渡す。"""
        self.root.after(0, self.start_or_pause)

    def _hotkey_abort(self) -> None:
        """ホットキースレッドから GUI スレッドへ中断処理を渡す。"""
        self.root.after(0, self.abort_drawing)

    def _on_progress(self, value: float) -> None:
        """進捗表示を更新する。"""
        percent = max(0.0, min(100.0, value * 100.0))

        def apply() -> None:
            self.progress["value"] = percent
            self.progress_label.configure(text=f"{percent:.1f}%")

        self.root.after(0, apply)

    def _on_status(self, text: str) -> None:
        """状態表示を更新する。"""
        mapping = {
            "Drawing": "描画中...",
            "Paused": "一時停止中（Scroll Lock で再開）",
            "Aborted": "中断しました",
            "Done": "描画が完了しました",
        }
        label = mapping.get(text, text)
        self.root.after(0, lambda: self.status_label.configure(text=label))

    def _on_done(self) -> None:
        """描画終了後の後処理。"""
        self.root.after(0, lambda: None)

    def _on_close(self) -> None:
        """終了時に描画とホットキーを止める。"""
        self.drawer.abort()
        if self.hotkeys is not None:
            self.hotkeys.stop()
        self.root.destroy()

    def run(self) -> None:
        """メインループを開始する。"""
        self.root.mainloop()


def run_app() -> None:
    """アプリを起動する。"""
    FakeDrawApp().run()
