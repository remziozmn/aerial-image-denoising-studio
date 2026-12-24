"""Balanced filtrelerin kayıtlı ortalamalarını gürültü düzeyine göre çizer."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from .icons import FILTER_COLORS


class PerformanceChart(QWidget):
    def __init__(self, data, state):
        super().__init__()
        self.series = data.series
        self.state = state
        self.setMinimumSize(345, 147)
        self.setMouseTracking(True)
        self.configure("gaussian", "mean_psnr_db")

    def configure(self, noise, metric):
        self.noise = noise
        self.metric_key = metric
        self.rows = self.series[noise]
        self.levels = sorted(self.rows)
        self.update()

    def x(self, level):
        first, last = self.levels[0], self.levels[-1]
        return 34 + (self.width() - 56) * (level - first) / (last - first)

    def level_text(self, level):
        return f"σ {level:g}" if self.noise == "gaussian" else f"{level:.0%}"

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        font = painter.font()
        font.setPixelSize(12)
        painter.setFont(font)
        top, bottom = 11, self.height() - 56
        ticks = [10, 20, 30, 40] if self.metric_key == "mean_psnr_db" else [0, .25, .5, .75, 1]

        def y(value):
            return bottom - (bottom - top) * (value - ticks[0]) / (ticks[-1] - ticks[0])

        for tick in ticks:
            painter.setPen(QPen(QColor("#C7D5E5" if self.state.light else "#314059"), 1, Qt.DashLine))
            painter.drawLine(QPointF(34, y(tick)), QPointF(self.width() - 22, y(tick)))
            painter.setPen(QColor(self.state.color("noisy")))
            painter.drawText(QRectF(0, y(tick) - 10, 27, 20), Qt.AlignVCenter | Qt.AlignRight,
                             self.state.number(tick, 0 if tick >= 1 or tick == 0 else 2))

        for level in self.levels:
            painter.drawText(QRectF(self.x(level) - 22, bottom + 5, 44, 18),
                             Qt.AlignCenter, self.level_text(level))

        for name in reversed(FILTER_COLORS):
            color = QColor(self.state.color(name))
            points = QPolygonF([QPointF(self.x(level), y(float(self.rows[level][name][self.metric_key])))
                                for level in self.levels])
            pen = QPen(color, 2.4)
            if name == "noisy":
                pen.setStyle(Qt.DashLine)
                pen.setWidthF(1.7)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPolyline(points)
            painter.setPen(QPen(color, 2))
            painter.setBrush(QColor("#FFFFFF" if self.state.light else "#151F32"))
            for point in points:
                painter.drawEllipse(point, 3.3, 3.3)

        widths = [painter.fontMetrics().horizontalAdvance(self.state.t(k)) + 18 for k in FILTER_COLORS]
        spacing = min(28, (self.width() - sum(widths)) / 3)
        x = (self.width() - sum(widths) - spacing * 3) / 2
        for key, width in zip(FILTER_COLORS, widths):
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(self.state.color(key)))
            painter.drawEllipse(QPointF(x + 4, self.height() - 10), 4, 4)
            painter.setPen(QColor("#41526C" if self.state.light else "#CBD5E1"))
            painter.drawText(QRectF(x + 14, self.height() - 20, width, 20),
                             Qt.AlignVCenter | Qt.AlignLeft, self.state.t(key))
            x += width + spacing
        painter.end()

    def mouseMoveEvent(self, event):
        if event.position().y() > self.height() - 30:
            QToolTip.hideText()
            return
        level = min(self.levels, key=lambda value: abs(self.x(value) - event.position().x()))
        lines = [self.level_text(level)]
        psnr = self.metric_key == "mean_psnr_db"
        for key in FILTER_COLORS:
            value = self.state.number(float(self.rows[level][key][self.metric_key]), 2 if psnr else 4)
            lines.append(f"{self.state.t(key)}   {value}" + (" dB" if psnr else ""))
        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)
