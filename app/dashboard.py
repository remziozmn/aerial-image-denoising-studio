"""Veri setinden örnekler ve bağımsız değerlendirme sonuçları."""

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from .chart import PerformanceChart
from .data import load_rgb
from .icons import FILTER_COLORS, TEAL, icon
from .widgets import badge, button, combo, divider, label, panel


class SampleButton(QPushButton):
    """Önizleme kutusunda görüntüyü orantılı büyütüp ortasından kırpar."""

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setMinimumHeight(115)

    def set_sample(self, record, caption):
        if getattr(self, "record", None) != record:
            self.record = record
            self.image = load_rgb(record.path)
        self.setText(caption)
        self.setToolTip(record.path.name)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        path = QPainterPath()
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path.addRoundedRect(box, 11, 11)
        p.setClipPath(path)
        if not self.image.isNull():
            h, w = self.image.height(), self.image.width()
            factor = max(self.width() / w, self.height() / h)
            source = QRectF(0, 0, self.width() / factor, self.height() / factor)
            source.moveCenter(QRectF(self.image.rect()).center())
            p.drawImage(box, self.image, source)
        fade = QLinearGradient(0, self.height() * .45, 0, self.height())
        fade.setColorAt(0, QColor(5, 11, 24, 0))
        fade.setColorAt(1, QColor(5, 11, 24, 228))
        p.fillRect(self.rect(), fade)
        font = self.font()
        font.setPixelSize(15)
        font.setWeight(font.Weight.DemiBold)
        p.setFont(font)
        p.setPen(Qt.white)
        caption = p.fontMetrics().elidedText(self.text(), Qt.ElideRight, self.width() - 26)
        p.drawText(14, self.height() - 14, caption)
        if self.underMouse() or self.hasFocus():
            p.setClipping(False)
            p.setPen(QPen(QColor(TEAL), 2))
            p.drawPath(path)
            corner = self.rect().adjusted(self.width() - 39, 9, -9, 39 - self.height())
            p.setBrush(QColor("#BB0F172A"))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(corner, 7, 7)
            icon("open", "#FFFFFF").paint(p, corner.adjusted(5, 5, -5, -5))
        p.end()


class Dashboard(QWidget):
    open_image = Signal(object)

    def __init__(self, data, state):
        super().__init__()
        self.state = state
        self.data = data
        self.labels = {}
        self.counts = {}
        self.cards = []
        self.scores = {}
        self.offset = 0
        samples = {"airplane": 62, "beach": 89, "overpass": 1, "harbor": 3, "golfcourse": 89}
        self.samples = [data.by_name[f"{key}{samples.get(key, 0):02}.tif"]
                        for key in dict.fromkeys([*samples, *data.classes])]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 22)
        layout.setSpacing(16)
        cards = QHBoxLayout()
        cards.setSpacing(15)
        for key, count, color in (
            ("images", len(data.inventory), TEAL), ("classes", len(data.classes), "#60A5FA"),
            ("evaluation_count", data.evaluation_count, "#B497FF"),
            ("methods", len(data.methods), "#FB923C"),
        ):
            card = panel()
            self.cards.append(card)
            card.setMinimumHeight(84)
            card.setMaximumHeight(120)
            row = QHBoxLayout(card)
            row.setContentsMargins(16, 5, 12, 5)
            row.setSpacing(14)
            row.addWidget(badge(key, color))
            details = QVBoxLayout()
            details.setSpacing(1)
            details.setAlignment(Qt.AlignVCenter)
            details.addWidget(self.caption(key, "secondary"))
            value = label("", "number")
            self.counts[value] = count
            details.addWidget(value)
            row.addLayout(details, 1)
            cards.addWidget(card, 1)
        layout.addLayout(cards, 16)

        preview = QVBoxLayout()
        preview.setSpacing(10)
        bar = QHBoxLayout()
        bar.addWidget(self.caption("preview"))
        self.scope = label("", "count")
        bar.addWidget(self.scope)
        bar.addStretch()
        self.previous = button("left")
        self.next = button("right")
        self.previous.clicked.connect(lambda: self.change_samples(-5))
        self.next.clicked.connect(lambda: self.change_samples(5))
        bar.addWidget(self.previous)
        bar.addWidget(self.next)
        preview.addLayout(bar)
        gallery = QHBoxLayout()
        gallery.setSpacing(13)
        self.tiles = []
        for _ in range(5):
            tile = SampleButton()
            tile.clicked.connect(lambda checked, item=tile: self.open_image.emit(item.record))
            gallery.addWidget(tile, 1)
            self.tiles.append(tile)
        preview.addLayout(gallery, 1)
        layout.addLayout(preview, 40)
        lower = QHBoxLayout()
        lower.setSpacing(16)
        lower.addWidget(self.performance_panel(), 61)
        lower.addWidget(self.summary_panel(), 39)
        layout.addLayout(lower, 49)
        state.language_changed.connect(self.translate)
        self.translate()

    def set_compact(self, compact):
        margin = 10 if compact else 22
        self.layout().setContentsMargins(22, margin, 22, margin)
        self.layout().setSpacing(10 if compact else 16)
        for card in self.cards:
            card.setMinimumHeight(72 if compact else 84)
        for tile in self.tiles:
            tile.setMinimumHeight(100 if compact else 115)
        self.layout().activate()

    def caption(self, key, role="heading"):
        self.labels[key] = label("", role)
        return self.labels[key]

    def performance_panel(self):
        card = panel()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(19, 15, 19, 14)
        layout.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = QVBoxLayout()
        title.setSpacing(2)
        title.addWidget(self.caption("performance"))
        title.addWidget(self.caption("balanced", "muted"))
        top.addLayout(title)
        top.addStretch()
        self.noise = combo()
        self.noise.setFixedWidth(158)
        self.noise.addItem("", "gaussian")
        self.noise.addItem("", "salt_pepper")
        self.metric_box = combo()
        self.metric_box.setFixedWidth(110)
        self.metric_box.addItem("PSNR (dB)", "mean_psnr_db")
        self.metric_box.addItem("SSIM", "mean_ssim")
        top.addWidget(self.noise)
        top.addWidget(self.metric_box)
        layout.addLayout(top)
        self.chart = PerformanceChart(self.data, self.state)
        self.noise.currentIndexChanged.connect(self.change_chart)
        self.metric_box.currentIndexChanged.connect(self.change_chart)
        layout.addWidget(self.chart, 1)
        return card

    def summary_panel(self):
        card = panel()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 15, 20, 10)
        layout.setSpacing(3)
        layout.addWidget(self.caption("highlights"))
        layout.addWidget(self.caption("best", "muted"))
        layout.addSpacing(5)
        for noise in ("gaussian", "salt_pepper"):
            if self.scores:
                layout.addWidget(divider())
            row = QHBoxLayout()
            row.setSpacing(12)
            result = self.data.best[noise]
            name = result["filter_name"]
            color = FILTER_COLORS[name]
            row.addWidget(badge(noise, color, 40))
            info = QVBoxLayout()
            info.setAlignment(Qt.AlignVCenter)
            info.setSpacing(5)
            info.addWidget(self.caption(noise + "_noise", "strong"))
            method = self.caption(name)
            method.setStyleSheet(f"color: {color}; font-weight: 600")
            info.addWidget(method)
            row.addLayout(info)
            row.addStretch()
            values = QVBoxLayout()
            values.setAlignment(Qt.AlignVCenter)
            values.setSpacing(2)
            psnr, ssim = label("", "score"), label("", "muted")
            values.addWidget(psnr, 0, Qt.AlignRight)
            values.addWidget(ssim, 0, Qt.AlignRight)
            self.scores[noise] = psnr, ssim
            row.addLayout(values)
            layout.addLayout(row, 1)
        return card

    def change_chart(self):
        self.chart.configure(self.noise.currentData(), self.metric_box.currentData())

    def change_samples(self, step):
        self.offset = (self.offset + step) % len(self.samples)
        for i, tile in enumerate(self.tiles):
            record = self.samples[(self.offset + i) % len(self.samples)]
            tile.set_sample(record, self.state.t(record.category))

    def translate(self):
        self.scope.setText(self.data.scope(self.state))
        t = self.state.t
        for key, widget in self.labels.items():
            widget.setText(t(key))
            if key in FILTER_COLORS:
                widget.setStyleSheet(f"color: {self.state.color(key)}; font-weight: 600")
        for widget, value in self.counts.items():
            widget.setText(self.state.number(value))
        for i, (noise, (psnr, ssim)) in enumerate(self.scores.items()):
            self.noise.setItemText(i, t(noise + "_noise"))
            result = self.data.best[noise]
            psnr.setText(self.state.number(float(result["mean_psnr_db"]), 2) + " dB")
            ssim.setText("SSIM  " + self.state.number(float(result["mean_ssim"]), 4))
        self.noise.setAccessibleName(t("noise_type"))
        self.metric_box.setAccessibleName(t("metric"))
        self.previous.setToolTip(t("prev_set"))
        self.next.setToolTip(t("next_set"))
        self.chart.update()
        self.change_samples(0)
