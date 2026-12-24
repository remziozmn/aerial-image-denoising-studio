"""Sayfalarda ortak kullanılan küçük arayüz bileşenleri."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFrame, QLabel, QListView, QPushButton, QSizePolicy,
)

from .icons import MUTED, icon


def label(text="", role=""):
    widget = QLabel(text)
    widget.setObjectName(role)
    return widget


def panel():
    frame = QFrame()
    frame.setObjectName("panel")
    return frame


def divider(vertical=False):
    line = QFrame()
    line.setObjectName("divider")
    if vertical:
        line.setFixedSize(1, 22)
    else:
        line.setFixedHeight(1)
    return line


def button(symbol=None, role="tool", color="#CBD5E1"):
    widget = QPushButton()
    widget.setObjectName(role)
    widget.setCursor(Qt.PointingHandCursor)
    if symbol:
        widget.setIcon(icon(symbol, color))
        widget.setIconSize(QSize(18, 18))
    if role in ("tool", "plain"):
        widget.setFixedSize(32, 32)
    return widget


def badge(symbol, color=MUTED, size=44):
    widget = label()
    widget.setFixedSize(size, size)
    widget.setAlignment(Qt.AlignCenter)
    widget.setStyleSheet(f"background: #1A{color[1:]}; border-radius: 10px;")
    side = size // 2 + 2
    widget.setPixmap(icon(symbol, color).pixmap(QSize(side, side), QApplication.instance().devicePixelRatio()))
    return widget


def combo():
    widget = QComboBox()
    widget.setView(QListView())
    widget.setMaxVisibleItems(12)
    widget.setCursor(Qt.PointingHandCursor)
    widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return widget
