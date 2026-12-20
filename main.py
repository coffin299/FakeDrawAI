"""FakeDrawAI の起動口。bytecode を出さずに GUI を立ち上げる。"""

import sys

# __pycache__ を作らない
sys.dont_write_bytecode = True

from src.gui import run_app  # noqa: E402


def main() -> None:
    """GUI を起動する。"""
    # メインループへ入る
    run_app()


if __name__ == "__main__":
    # スクリプト直接実行時だけ起動する
    main()
