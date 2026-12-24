"""Görünür küçük resimleri çizer ve seçilen RGB görüntüde gezinmeyi sağlar."""

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QListView, QStyle, QStyledItemDelegate, QWidget

from .data import load_rgb, thumbnail
from .icons import MUTED, TEAL


class ImageList(QAbstractListModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.items = []

    def replace(self, items):
        self.beginResetModel()
        self.items = items
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role):
        if index.isValid() and role in (Qt.DisplayRole, Qt.ToolTipRole):
            return self.items[index.row()].path.name


class TileDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return self.parent().gridSize()

    def paint(self, painter, option, index):
        # Model sadece dosya bilgisi taşır. Görünmeyen hücreler TIFF açmaz.
        item = index.model().items[index.row()]
        image = thumbnail(item.path)
        painter.save()
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        box = QRectF(option.rect).adjusted(5, 5, -5, -26)
        path = QPainterPath()
        path.addRoundedRect(box, 7, 7)
        painter.setClipPath(path)
        painter.fillRect(box, QColor("#0B1120"))
        if not image.isNull():
            scale = min(box.width() / image.width(), box.height() / image.height())
            target = QRectF(0, 0, image.width() * scale, image.height() * scale)
            target.moveCenter(box.center())
            painter.drawImage(target, image)
        painter.setClipping(False)
        if selected or hover:
            painter.setPen(QPen(QColor(TEAL if selected else "#C5D7EB"), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)
        light = option.palette.base().color().lightness() > 150
        color = ("#087C73" if selected else "#31415A") if light else (TEAL if selected else "#C5D1E2")
        painter.setPen(QColor(color))
        font = option.font
        font.setPixelSize(12)
        font.setBold(selected)
        painter.setFont(font)
        text = painter.fontMetrics().elidedText(item.path.name, Qt.ElideMiddle, int(box.width()))
        painter.drawText(QRectF(box.left(), box.bottom() + 2, box.width(), 20), Qt.AlignCenter, text)
        painter.restore()


class Gallery(QListView):
    def __init__(self):
        super().__init__()
        self.setObjectName("gallery")
        self.setModel(ImageList(self))
        self.setViewMode(QListView.IconMode)
        self.setMovement(QListView.Static)
        self.setResizeMode(QListView.Adjust)
        self.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setUniformItemSizes(True)
        self.setGridSize(QSize(110, 131))
        self.setItemDelegate(TileDelegate(self))
        self.setCursor(Qt.PointingHandCursor)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = self.viewport().width()
        # Qt satır sonunda bir piksel boşluk bekler.
        side = max(1, (width - 1) // max(2, width // 123))
        self.setGridSize(QSize(side, side + 21))
        QTimer.singleShot(0, self.center_selection)

    def center_selection(self):
        if not self.currentIndex().isValid():
            return
        height = self.gridSize().height()
        rows_above = max(0, (self.viewport().height() // height - 1) // 2)
        bar = self.verticalScrollBar()
        top = self.visualRect(self.currentIndex()).top() + bar.value()
        bar.setValue(top - rows_above * height)


class ImageCanvas(QWidget):
    zoom_changed = Signal(float)

    def __init__(self, state):
        super().__init__()
        self.state = state
        self.image = QImage()
        self.inset = 24
        self.offset = QPointF()
        self.zoom = 1.
        self.fitted = True
        self.drag_start = None
        self.setMinimumSize(240, 235)

    def display(self, record):
        self.set_image(load_rgb(record.path) if record else QImage())

    def set_image(self, image):
        self.image = image
        self.setCursor(Qt.ArrowCursor if self.image.isNull() else Qt.OpenHandCursor)
        self.fit()
        if self.state.prefs["zoom"] == "actual" and not image.isNull():
            self.zoom_by(1 / (self.devicePixelRatioF() * self.zoom))

    def fit(self):
        self.fitted = True
        self.offset = QPointF()
        self.zoom = 1.
        if not self.image.isNull():
            self.zoom = min((self.width() - 2 * self.inset) / self.image.width(),
                            (self.height() - 2 * self.inset) / self.image.height())
        self.zoom_changed.emit(self.zoom)
        self.update()

    def reset(self):
        self.offset = QPointF()
        self.zoom_by(1 / self.zoom)

    def zoom_by(self, factor, anchor=None):
        if self.image.isNull():
            return
        self.fitted = False
        new_zoom = min(24., max(.1, self.zoom * factor))
        point = anchor - QRectF(self.rect()).center() if anchor is not None else QPointF()
        self.offset = point + (self.offset - point) * (new_zoom / self.zoom)
        self.zoom = new_zoom
        self.constrain()
        self.zoom_changed.emit(self.zoom)
        self.update()

    def constrain(self):
        # Sürükleme sırasında görüntünün bir kısmı her zaman görünür kalsın.
        x = (self.width() + self.image.width() * self.zoom) / 2 - 36
        y = (self.height() + self.image.height() * self.zoom) / 2 - 36
        self.offset = QPointF(max(-x, min(x, self.offset.x())), max(-y, min(y, self.offset.y())))

    def resizeEvent(self, event):
        if self.fitted:
            self.fit()
        else:
            self.constrain()

    def wheelEvent(self, event):
        self.zoom_by(1.2 ** (event.angleDelta().y() / 120), event.position())
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self.image.isNull():
            self.drag_start = event.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag_start is not None:
            self.fitted = False
            self.offset += event.position() - self.drag_start
            self.drag_start = event.position()
            self.constrain()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.drag_start is not None:
            self.drag_start = None
            self.setCursor(Qt.OpenHandCursor)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0B1322"))
        p.setPen(QPen(QColor("#26354A"), 1.2))
        for x in range(10, self.width(), 18):
            p.drawPoints([QPointF(x, y) for y in range(10, self.height(), 18)])
        if self.image.isNull():
            p.setPen(QColor(MUTED))
            p.drawText(self.rect().adjusted(10, 0, -10, 0), Qt.AlignCenter | Qt.TextWordWrap, self.empty_text())
        else:
            p.setRenderHint(QPainter.SmoothPixmapTransform, self.state.prefs["smooth"])
            target = QRectF(0, 0, self.image.width() * self.zoom, self.image.height() * self.zoom)
            target.moveCenter(QRectF(self.rect()).center() + self.offset)
            self.draw_image(p, target)
        p.end()

    def empty_text(self):
        return self.state.t("unavailable" if self.state.selected else "none")

    def draw_image(self, painter, target):
        painter.drawImage(target, self.image)
