"""Eşlenebilen görüntü alanları, tam ekran inceleme ve sürüklenebilir karşılaştırma."""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPen
from PySide6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout, QWidget, QRubberBand

from .data import rgb_image
from .icons import MUTED, TEAL
from .viewer import ImageCanvas
from .widgets import button, label, panel


class StudioCanvas(ImageCanvas):
    interacted = Signal(object)
    activated = Signal(object)

    def __init__(self, state, fullscreen=False):
        super().__init__(state)
        self.inset = 10
        self.setMinimumSize(185, 165)
        self.secondary = QImage()
        self.split_names = ("noisy", "after")
        self.region = QRubberBand(QRubberBand.Rectangle, self)
        self.select_region = False
        self.split = .5
        self.dragging_line = False
        self.fullscreen = fullscreen
        self.message = "unavailable"

    def empty_text(self):
        return self.state.t(self.message)

    def copy_view(self, other):
        if other.fitted:
            self.fit()
        else:
            self.fitted = False
            self.zoom = other.zoom
            self.offset = QPointF(other.offset)
            self.constrain()
            self.update()

    def mousePressEvent(self, event):
        self.activated.emit(self)
        if (self.select_region or event.modifiers() & Qt.ShiftModifier) and not self.image.isNull():
            self.corner = event.position()
            self.region.setGeometry(QRectF(self.corner, self.corner).toRect())
            self.region.show()
            return
        if (not self.secondary.isNull() and event.button() == Qt.LeftButton
                and abs(event.position().x() - self.width() * self.split) <= 15):
            self.dragging_line = True
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.region.isVisible():
            self.region.setGeometry(QRectF(self.corner, event.position()).normalized().toRect())
        elif self.dragging_line:
            self.split = max(.02, min(.98, event.position().x() / self.width()))
            self.update()
        elif self.drag_start is not None:
            super().mouseMoveEvent(event)
            self.interacted.emit(self)
        elif not self.secondary.isNull():
            close = abs(event.position().x() - self.width() * self.split) <= 15
            self.setCursor(Qt.SplitHCursor if close else Qt.OpenHandCursor)

    def mouseReleaseEvent(self, event):
        if self.region.isVisible():
            rect = self.region.geometry().intersected(self.rect())
            self.region.hide()
            if min(rect.width(), rect.height()) > 5:
                self.offset += QRectF(self.rect()).center() - QRectF(rect).center()
                self.zoom_by(min(self.width() / rect.width(), self.height() / rect.height()))
                self.interacted.emit(self)
            return
        self.dragging_line = False
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if not self.image.isNull():
            super().wheelEvent(event)
            self.interacted.emit(self)

    def draw_image(self, p, target):
        super().draw_image(p, target)
        if self.secondary.isNull():
            return
        x = self.width() * self.split
        y = self.height() / 2
        p.save()
        p.setClipRect(QRectF(x, 0, self.width() - x, self.height()))
        p.drawImage(target, self.secondary)
        p.restore()
        p.setRenderHint(p.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#F1F5F9"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        for key, left in [(self.split_names[0], 14), (self.split_names[1], self.width() - 130)]:
            tag = QRectF(left, 12, 116, 27)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#DC151F32"))
            p.drawRoundedRect(tag, 6, 6)
            p.setPen(QColor("#F1F5F9"))
            p.drawText(tag, Qt.AlignCenter, self.state.t(key))
        p.setPen(QPen(QColor("#F1F5F9"), 2))
        p.setBrush(QColor("#0F172A"))
        p.drawEllipse(QPointF(x, y), 15, 15)
        for side in (-1, 1):
            for dy in (-4, 4):
                p.drawLine(QPointF(x + side * 8, y), QPointF(x + side * 4, y + dy))

    def mouseDoubleClickEvent(self, event):
        if self.fullscreen:
            self.window().accept()
        else:
            self.preview()

    def preview(self):
        if self.image.isNull():
            return
        self.drag_start = None
        self.dragging_line = False
        self.setCursor(Qt.OpenHandCursor)
        dialog = QDialog(self, Qt.FramelessWindowHint)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(8, 8, 8, 8)
        bar = QHBoxLayout()
        bar.addWidget(label(self.state.selected.path.name, "strong"))
        bar.addStretch()
        close = button(role="fit")
        close.setText(self.state.t("close_preview") + "   Esc")
        close.clicked.connect(dialog.accept)
        bar.addWidget(close)
        layout.addLayout(bar)
        canvas = StudioCanvas(self.state, fullscreen=True)
        canvas.set_image(self.image)
        canvas.secondary = self.secondary
        canvas.split_names = self.split_names
        canvas.split = self.split
        layout.addWidget(canvas, 1)
        dialog.setWindowState(Qt.WindowFullScreen)
        dialog.exec()
        self.split = canvas.split
        self.update()
        dialog.deleteLater()


class ImagePane(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.pixels = None
        self.frame = panel()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.frame)
        layout = QVBoxLayout(self.frame)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        header = self.header = QHBoxLayout()
        header.setContentsMargins(12, 3, 5, 3)
        header.setSpacing(7)
        self.dot = label()
        self.dot.setFixedSize(8, 8)
        self.title = label("", "strong")
        self.tag = label("", "muted")
        self.expand = button("fullscreen", "plain", MUTED)
        self.canvas = StudioCanvas(state)
        self.expand.clicked.connect(self.canvas.preview)
        header.addWidget(self.dot)
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.tag)
        header.addWidget(self.expand)
        layout.addLayout(header)
        layout.addWidget(self.canvas, 1)
        layout.addSpacing(6)

    def resizeEvent(self, event):
        compact = self.width() < 350
        self.header.setContentsMargins(8 if compact else 12, 3, 3 if compact else 5, 3)
        self.header.setSpacing(4 if compact else 7)
        super().resizeEvent(event)

    def display(self, title, pixels, tag="", color=TEAL, message="unavailable"):
        self.title.setText(self.state.t(title))
        self.dot.setStyleSheet(f"background: {color}; border-radius: 4px")
        self.tag.setText(tag)
        self.tag.setVisible(self.state.prefs["info"])
        self.expand.setToolTip(self.state.t("fullscreen"))
        self.expand.setEnabled(pixels is not None)
        self.canvas.message = message
        if self.pixels is not pixels:
            keep_view = pixels is not None and self.pixels is not None and not self.canvas.fitted
            self.pixels = pixels
            if keep_view and title in ("difference", "filtered", "noisy_image", "gaussian", "median", "bilateral"):
                self.canvas.image = rgb_image(pixels)
            else:
                self.canvas.set_image(rgb_image(pixels) if pixels is not None else QImage())
        self.canvas.update()


class ViewControls(QWidget):
    def __init__(self, state, panes):
        super().__init__()
        self.state = state
        self.canvases = [pane.canvas for pane in panes]
        self.active = self.canvases[0]
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.sync = button("sync")
        self.sync.setCheckable(True)
        self.sync.setChecked(state.prefs["sync"])
        state.preferences_changed.connect(self.preference)
        self.sync.clicked.connect(lambda: self.changed(self.active))
        self.minus = button("minus", "plain")
        self.plus = button("plus", "plain")
        self.value = label("", "strong")
        self.value.setFixedWidth(54)
        self.value.setAlignment(Qt.AlignCenter)
        self.actual = button(role="fit")
        self.actual.setText("100%")
        self.fit = button("fit")
        self.reset = button("reset")
        self.minus.clicked.connect(lambda: self.zoom(1 / 1.2))
        self.plus.clicked.connect(lambda: self.zoom(1.2))
        self.actual.clicked.connect(lambda: self.zoom(1 / (self.active.zoom * self.devicePixelRatioF())))
        self.fit.clicked.connect(self.fit_view)
        self.reset.clicked.connect(self.reset_all)
        for widget in (self.sync, self.minus, self.value, self.plus, self.actual, self.fit, self.reset):
            row.addWidget(widget)
        for canvas in self.canvases:
            canvas.interacted.connect(self.changed)
            canvas.activated.connect(self.activate)
            canvas.zoom_changed.connect(self.show_zoom)
        self.translate()

    def preference(self, key):
        if key == "sync":
            self.sync.setChecked(self.state.prefs[key])
            self.changed(self.active)

    def translate(self):
        for widget, key in [(self.sync, "sync"), (self.minus, "zoom_out"), (self.plus, "zoom_in"),
                            (self.actual, "actual"), (self.fit, "fit"), (self.reset, "reset_view")]:
            widget.setToolTip(self.state.t(key))

    def activate(self, canvas):
        if not canvas.image.isNull():
            self.active = canvas
            self.show_zoom()

    def show_zoom(self):
        zoom = self.active.zoom * self.devicePixelRatioF()
        self.value.setText("—" if self.active.image.isNull() else f"{zoom:.0%}")

    def changed(self, canvas):
        self.activate(canvas)
        if self.sync.isChecked():
            for other in self.canvases:
                if other != canvas and not other.image.isNull() and not other.isHidden():
                    other.copy_view(canvas)

    def zoom(self, factor):
        self.active.zoom_by(factor)
        self.changed(self.active)

    def fit_view(self):
        self.active.fit()
        self.changed(self.active)

    def reset_all(self):
        for canvas in self.canvases:
            canvas.split = .5
            canvas.fit()
        self.show_zoom()
