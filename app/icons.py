"""Ölçeklenebilir simgeleri tek renkli SVG yollarından çizer."""

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer


TEAL = "#2DD4BF"
MUTED = "#94A3B8"
FILTER_COLORS = {"gaussian": TEAL, "median": "#FB923C", "bilateral": "#B497FF", "noisy": MUTED}
PATHS = {
    "export": "M12 3v12 M7 10l5 5 5-5 M3 15v4q0 2 2 2h14q2 0 2-2v-4",
    "sync": "M10 13a5 5 0 0 0 7 0l4-4a5 5 0 0 0-7-7l-2 2 M14 11a5 5 0 0 0-7 0l-4 4a5 5 0 0 0 7 7l2-2",
    "difference": "M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18v18 M15 5v14 M18 7v10",
    "fullscreen": "M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6",
    "time": "M21 13a9 9 0 1 0-18 0 9 9 0 1 0 18 0 M12 8v5l3 2 M9 1h6",
    "play": "M6 3l14 9-14 9z",
    "dashboard": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    "explorer": "M3 6q0-2 2-2h5l2 3h7q2 0 2 2v9q0 2-2 2H5q-2 0-2-2z M3 10h18",
    "noise": "M2 12h2m2-4v8m4-13v18m4-15v12m4-9v6m3-3h1",
    "denoising": "M3 18l10-10 3 3L6 21z M10 11l3 3 M6 3v5 M3.5 5.5h5 M18 2v5 M15.5 4.5h5 M18 15v5 M15.5 17.5h5",
    "comparison": "M12 2v20 M8 5H4q-2 0-2 2v10q0 2 2 2h4 M16 5h4q2 0 2 2v10q0 2-2 2h-4 M2 14l4-4 2 2 M16 13l2-2 4 4",
    "smart": "M10 4c1.5 7 2 7.5 8 9-6 1.5-6.5 2-8 9-1.5-7-2-7.5-8-9 6-1.5 6.5-2 8-9z M19 2v6m-3-3h6",
    "analytics": "M3 3v16q0 2 2 2h16 M8 16v-5 M13 16V5 M18 16V8",
    "settings": "M10 2h4l.6 2.5 2 .9 2.3-1.2 2.4 3.6-1.7 2 .2 2.3 2 1.6-1.7 4-2.7-.4-1.6 1.4-.1 2.4-4.3.8-1.1-2.3-2.2-.8-2.2 1.1-2.8-3.2 1.4-2.3-.5-2.2-2-1.5 1.7-4 2.6.3L8 5.5z M15.5 12a3.5 3.5 0 1 0-7 0 3.5 3.5 0 1 0 7 0",
    "sidebar": "M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2z M9 4v16",
    "database": "M3 6a9 3.5 0 1 0 18 0 9 3.5 0 1 0-18 0v12a9 3.5 0 0 0 18 0V6 M3 12a9 3.5 0 0 0 18 0",
    "images": "M7 5q0-2 2-2h10q2 0 2 2v10q0 2-2 2H9q-2 0-2-2z M3 7v12q0 2 2 2h12 M7 14l5-5 3 3 2-2 4 4 M16 7h.2",
    "classes": "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "evaluation_count": "M3 8V5q0-2 2-2h3m8 0h3q2 0 2 2v3 M3 16v3q0 2 2 2h3m8 0h3q2 0 2-2v-3 M7 12l3 3 7-7",
    "methods": "M3 5h3m4 0h11M3 12h11m4 0h3M3 19h5m4 0h9 M6 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M14 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0 M8 19a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
    "gaussian": "M2 19c6 0 5-14 10-14s4 14 10 14",
    "salt_pepper": "M4 4h.5 M12 4h.5 M20 4h.5 M8 8h.5 M16 8h.5 M4 12h.5 M12 12h.5 M20 12h.5 M8 16h.5 M16 16h.5 M4 20h.5 M12 20h.5 M20 20h.5",
    "right": "M9 5l7 7-7 7",
    "left": "M15 5l-7 7 7 7",
    "arrow": "M4 12h16 M13 5l7 7-7 7",
    "open": "M6 18L18 6 M7 6h11v11",
    "random": "M3 6h2c7 0 7 12 13 12h3m-3-3 3 3-3 3 M3 18h2q2 0 4-3 M14 8q2-2 4-2h3m-3-3 3 3-3 3",
    "search": "M17 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0 M15 15l6 6",
    "fit": "M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5 M7 9h10v6H7z",
    "reset": "M3 4v6h6 M3 10a9 9 0 1 1 2 8",
    "plus": "M4 12h16 M12 4v16",
    "minus": "M4 12h16",
    "details": "M22 12a10 10 0 1 0-20 0 10 10 0 1 0 20 0 M12 11v6 M12 7v.5",
    "statistics": "M2 12h5l3-8 4 16 3-8h5",
}
LOGO = (Path(__file__).resolve().parents[1] / "assets/logo.svg").read_text(encoding="utf-8")


@lru_cache(maxsize=128)
def icon(name, color=MUTED):
    svg = LOGO if name == "logo" else f"""
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
        <path d="{PATHS[name]}" fill="none" stroke="{color}" stroke-width="1.8"
        stroke-linecap="round" stroke-linejoin="round"/></svg>"""
    pixmap = QPixmap(120, 120)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return QIcon(pixmap)
