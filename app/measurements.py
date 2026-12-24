"""Görüntü kalitesi, iyileşme ve histogram değerlerini ekranda gösterir."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from .icons import MUTED, TEAL
from .processing import histogram
from .widgets import badge, divider, label, panel


METRICS = {"mse": "MSE", "psnr_db": "PSNR (dB)", "ssim": "SSIM"}


def value_text(state, value, digits=2, signed=False):
    if value is None:
        return "—"
    sign = "+" if signed and value > 0 else ""
    if math.isinf(value):
        return sign + ("−∞" if value < 0 else "∞")
    if 0 < abs(value) < 10 ** -digits:
        return sign + f"{value:.2e}".replace(".", "," if state.language == "tr" else ".")
    return sign + state.number(value, digits)


def level_text(state):
    options = state.studio.options
    if options is None:
        return "—"
    gaussian = options.kind == "gaussian"
    value = round(options.level * (1 if gaussian else 100), 1)
    number = state.number(value, 0 if value.is_integer() else 1)
    return "σ " + number if gaussian else number + "%"


class NoiseScores(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card = panel()
        outer.addWidget(card)
        row = QHBoxLayout(card)
        row.setContentsMargins(18, 10, 18, 10)
        row.setSpacing(20)
        self.cells = {}
        for key in (*METRICS, "noise_type", "level"):
            if self.cells:
                row.addWidget(divider(True))
            column = QVBoxLayout()
            column.setSpacing(3)
            title = label("", "muted")
            value = label("—", "measurement")
            column.addWidget(title)
            column.addWidget(value)
            row.addLayout(column, 1)
            self.cells[key] = title, value

    def refresh(self):
        session = self.state.studio
        for key, (title, value) in self.cells.items():
            if key in METRICS:
                title.setText(METRICS[key])
                title.setToolTip(self.state.t(key + "_tip"))
                number = session.noisy.metrics[key] if session.noisy else None
                value.setText(value_text(self.state, number, 4 if key == "ssim" else 2))
            else:
                title.setText(self.state.t(key))
                text = "—"
                if session.noisy:
                    text = level_text(self.state) if key == "level" else self.state.t(session.options.kind + "_noise")
                value.setText(text)


class FilterScores(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        table = panel()
        row.addWidget(table, 1)
        grid = QGridLayout(table)
        grid.setContentsMargins(18, 8, 18, 9)
        grid.setVerticalSpacing(3)
        self.headings = {}
        self.cells = {}
        for i, title in enumerate(("metric_name", "noisy", "after", "improvement")):
            self.headings[title] = label("", "muted")
            grid.addWidget(self.headings[title], 0, i, Qt.AlignRight if i else Qt.AlignLeft)
            grid.setColumnStretch(i, 1)
        grid.addWidget(divider(), 1, 0, 1, 4)
        for row_index, (key, name) in enumerate(METRICS.items(), 2):
            cells = [label(name), label(), label(), label()]
            self.cells[key] = cells
            for i, widget in enumerate(cells):
                grid.addWidget(widget, row_index, i, Qt.AlignRight if i else Qt.AlignLeft)

        timing = panel()
        timing.setFixedWidth(214)
        row.addWidget(timing)
        box = QHBoxLayout(timing)
        box.setContentsMargins(15, 6, 15, 6)
        box.setSpacing(13)
        box.addWidget(badge("time", TEAL, 38))
        column = QVBoxLayout()
        column.setAlignment(Qt.AlignVCenter)
        column.setSpacing(3)
        self.title = label("", "secondary")
        self.duration = label("", "score")
        column.addWidget(self.title)
        column.addWidget(self.duration)
        box.addLayout(column, 1)

    def refresh(self):
        t = self.state.t
        for name, widget in self.headings.items():
            widget.setText(t(name))
        before = self.state.studio.noisy
        after = self.state.studio.filtered
        for key, (title, noisy, filtered, delta) in self.cells.items():
            digits = 4 if key == "ssim" else 2
            title.setToolTip(t(key + "_tip"))
            noisy.setText(value_text(self.state, before.metrics[key] if before else None, digits))
            filtered.setText(value_text(self.state, after.metrics[key] if after else None, digits))
            change_key = "mse_reduction" if key == "mse" else "delta_" + key
            change = after.improvement[change_key] if after else None
            delta.setText(value_text(self.state, change, digits, True))
            role = "secondary" if not change else ("positive" if change > 0 else "negative")
            delta.setObjectName(role)
            delta.style().unpolish(delta)
            delta.style().polish(delta)
        self.title.setText(t("time"))
        self.title.setToolTip(t("time_tip"))
        self.duration.setText(value_text(self.state, after.time_ms, 3) + " ms" if after else "—")


class Histogram(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.setMinimumHeight(132)
        self.curves = []

    def refresh(self):
        session = self.state.studio
        self.curves = [histogram(session.original), histogram(session.noisy.pixels)] if session.noisy else []
        self.setToolTip(self.state.t("hist_tip"))
        self.update()

    def paintEvent(self, event):
        if not self.curves:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor("#151F32"))
        p.setPen(QColor("#293548"))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 11, 11)
        p.setPen(QColor("#F1F5F9"))
        p.drawText(16, 23, self.state.t("hist_title"))
        peak = max(int(max(curve)) for curve in self.curves)
        left, right, top, bottom = 58, self.width() - 22, 35, self.height() - 24
        for step in (0, .5, 1):
            y = bottom - step * (bottom - top)
            p.setPen(QColor("#334155"))
            p.drawLine(QPointF(left, y), QPointF(right, y))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(0, y - 10, left - 8, 20), Qt.AlignRight | Qt.AlignVCenter,
                       self.state.number(round(peak * step)))
        for i in (0, 64, 128, 192, 255):
            x = left + i / 255 * (right - left)
            p.drawText(QRectF(x - 17, bottom + 1, 34, 22), Qt.AlignCenter, str(i))
        for i, (curve, key, color) in enumerate(zip(self.curves, ("original", "noisy_image"), (TEAL, "#CBD5E1"))):
            x = right - 316 + i * 162
            p.setPen(QPen(QColor(color), 2))
            p.drawLine(x, 18, x + 16, 18)
            p.drawText(x + 24, 23, self.state.t(key))
            path = QPainterPath()
            for index, count in enumerate(curve):
                point = QPointF(left + index / 255 * (right - left), bottom - count / peak * (bottom - top))
                if index:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
            path.lineTo(right, bottom)
            path.lineTo(left, bottom)
            p.fillPath(path, QColor("#18" + color[1:]))
        p.end()
