"""Aerial Image Denoising Studio masaüstü uygulamasını başlatır."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    # Windows'ta sistem Python'u ile başlatıldığında projenin kurulu ortamını kullan.
    script = Path(__file__).resolve()
    python = script.parent / ".venv" / "Scripts" / "python.exe"
    if sys.prefix == sys.base_prefix and python.is_file() and Path(sys.executable) != python:
        return subprocess.call([str(python), str(script), *sys.argv[1:]])

    parser = argparse.ArgumentParser(description="Aerial Image Denoising Studio")
    parser.add_argument("--dataset", type=Path, help="Full UC Merced Images directory or its parent")
    args = parser.parse_args()
    if args.dataset:
        os.environ["UCMERCED_IMAGES"] = str(args.dataset.expanduser().resolve())
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        from app.window import MainWindow
    except ImportError as error:
        print(f"Cannot load a dependency ({error}). Run Setup.bat or install requirements.txt.", file=sys.stderr)
        return 1

    app = QApplication(sys.argv[:1])
    try:
        window = MainWindow()
    except (OSError, ValueError, KeyError) as error:
        QMessageBox.critical(None, "Aerial Image Denoising Studio", str(error))
        return 1
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
