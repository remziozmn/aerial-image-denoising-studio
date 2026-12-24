"""Veri seti tarayıcısı, seçili görüntü ve önceden hesaplanmış istatistikler."""

import random

from PySide6.QtCore import QSignalBlocker, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QLabel, QLineEdit, QSizePolicy, QVBoxLayout, QWidget,
)

from .data import rgb_image
from .icons import TEAL, icon
from .viewer import Gallery, ImageCanvas
from .widgets import button, combo, divider, label, panel


class FilenameLabel(QLabel):
    def set_filename(self, name):
        self.setToolTip(name)
        self.setText(self.fontMetrics().elidedText(name, Qt.ElideMiddle, max(0, self.width() - 6)))

    def resizeEvent(self, event):
        self.set_filename(self.toolTip())


class Explorer(QWidget):
    def __init__(self, data, state):
        super().__init__()
        self.data = data
        self.state = state
        self.initialized = False
        self.labels = {}
        self.values = {}
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 16, 18, 16)
        row.setSpacing(14)
        row.addWidget(self.library_panel(), 26)
        row.addWidget(self.preview_panel(), 50)
        self.info_card = self.info_panel()
        row.addWidget(self.info_card, 24)
        self.classes.currentIndexChanged.connect(self.filter_images)
        self.search.textChanged.connect(self.filter_images)
        self.gallery.selectionModel().currentChanged.connect(self.select_current)
        self.state.selection_changed.connect(self.display)
        self.state.language_changed.connect(self.translate)
        self.translate()

    def caption(self, key, role="heading"):
        self.labels[key] = label("", role)
        return self.labels[key]

    def library_panel(self):
        card = panel()
        card.setMinimumWidth(236)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 15, 9, 10)
        layout.setSpacing(10)
        controls = QVBoxLayout()
        controls.setContentsMargins(4, 0, 7, 2)
        controls.setSpacing(10)
        heading = QHBoxLayout()
        heading.addWidget(self.caption("library"))
        heading.addStretch()
        self.count = label("", "count")
        heading.addWidget(self.count)
        controls.addLayout(heading)
        self.classes = combo()
        self.classes.setSizeAdjustPolicy(self.classes.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for key in ["all", *self.data.classes]:
            self.classes.addItem("", key)
        controls.addWidget(self.classes)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.LeadingPosition)
        colors = self.search.palette()
        colors.setColor(QPalette.PlaceholderText, QColor("#94A3B8"))
        self.search.setPalette(colors)
        controls.addWidget(self.search)
        layout.addLayout(controls)
        self.gallery = Gallery()
        layout.addWidget(self.gallery, 1)
        return card

    def preview_panel(self):
        card = panel()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(15, 11, 13, 11)
        top.setSpacing(7)
        image_icon = label()
        image_icon.setPixmap(icon("images", TEAL).pixmap(QSize(20, 20), self.devicePixelRatioF()))
        top.addWidget(image_icon)
        self.filename = FilenameLabel()
        self.filename.setObjectName("strong")
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        top.addWidget(self.filename, 1)
        self.position = label("", "muted")
        top.addWidget(self.position)
        self.previous = button("left")
        self.next = button("right")
        self.previous.clicked.connect(lambda: self.move_selection(-1))
        self.next.clicked.connect(lambda: self.move_selection(1))
        top.addWidget(self.previous)
        top.addWidget(self.next)
        layout.addLayout(top)
        layout.addWidget(divider())
        self.canvas = ImageCanvas(self.state)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(divider())
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(5, 11, 5, 11)
        toolbar.setSpacing(3)
        self.zoom_out = button("minus", "plain")
        self.zoom_in = button("plus", "plain")
        self.zoom = label("", "strong")
        self.zoom.setFixedWidth(57)
        self.zoom.setAlignment(Qt.AlignCenter)
        self.fit = button("fit", "fit")
        self.reset = button("reset", "plain")
        self.zoom_out.clicked.connect(lambda: self.canvas.zoom_by(1 / 1.2))
        self.zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.2))
        self.fit.clicked.connect(self.canvas.fit)
        self.reset.clicked.connect(self.canvas.reset)
        self.canvas.zoom_changed.connect(lambda z: self.zoom.setText(f"{z:.0%}"))
        toolbar.addStretch()
        for widget in [self.zoom_out, self.zoom, self.zoom_in, divider(True), self.fit, self.reset]:
            toolbar.addWidget(widget)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        return card

    def info_panel(self):
        card = panel()
        card.setMinimumWidth(240)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(9)
        for section, fields in (
            ("details", ["filename", "class", "resolution", "channels", "size", "partition"]),
            ("statistics", ["mean", "contrast", "entropy", "edges"]),
        ):
            if section == "statistics":
                layout.addSpacing(6)
                layout.addWidget(divider())
                layout.addSpacing(6)
            head = QHBoxLayout()
            glyph = label()
            glyph.setPixmap(icon(section, TEAL).pixmap(QSize(19, 19), self.devicePixelRatioF()))
            head.addWidget(glyph)
            head.addWidget(self.caption(section), 1)
            layout.addLayout(head)
            layout.addSpacing(3)
            for key in fields:
                title = self.caption(key, "secondary")
                value = label()
                value.setTextInteractionFlags(Qt.TextSelectableByMouse)
                self.values[key] = value
                if key in ("filename", "class"):
                    group = QVBoxLayout()
                    group.setSpacing(2)
                    group.addWidget(title)
                    group.addWidget(value)
                    value.setObjectName("strong")
                else:
                    group = QHBoxLayout()
                    group.setSpacing(5)
                    group.addWidget(title)
                    group.addStretch()
                    group.addWidget(value)
                    if key == "partition":
                        value.setObjectName("count")
                layout.addLayout(group)
                layout.addStretch(1)
        layout.addStretch(4)
        return card

    def open_image(self, item=None):
        if item is None and self.initialized:
            return
        self.initialized = True
        if item is None:
            item = self.data.by_name["airplane62.tif"]
            category = "all"
        else:
            category = item.category
        with QSignalBlocker(self.classes), QSignalBlocker(self.search):
            self.classes.setCurrentIndex(self.classes.findData(category))
            self.search.clear()
        self.filter_images(preferred=item)
        self.gallery.center_selection()

    def filter_images(self, *args, preferred=None):
        category = self.classes.currentData()
        query = self.search.text().strip().casefold()
        items = [item for item in self.data.images
                 if (category == "all" or item.category == category)
                 and query in item.path.name.casefold()]
        model = self.gallery.model()
        model.replace(items)
        self.count.setText(self.state.number(len(items)))
        if items:
            record = preferred or self.state.selected
            row = items.index(record) if record in items else 0
            self.go_to(row)
        else:
            self.state.select(None)

    def go_to(self, row):
        index = self.gallery.model().index(row, 0)
        self.gallery.setCurrentIndex(index)
        self.gallery.scrollTo(index, QAbstractItemView.EnsureVisible)

    def move_selection(self, step):
        count = self.gallery.model().rowCount()
        if count:
            self.go_to((self.gallery.currentIndex().row() + step) % count)

    def random_image(self):
        count = self.gallery.model().rowCount()
        if count > 1:
            self.move_selection(random.randrange(1, count))

    def select_current(self, index):
        if index.isValid():
            item = self.gallery.model().items[index.row()]
            if self.state.selected == item:
                self.update_position()
            else:
                self.state.select(item)

    def display(self, item):
        rgb = self.state.studio.original
        self.canvas.set_image(rgb_image(rgb) if rgb is not None else QImage())
        self.filename.set_filename(item.path.name if item else "")
        self.update_position()
        for control in (self.zoom_in, self.zoom_out, self.fit, self.reset):
            control.setEnabled(not self.canvas.image.isNull())
        self.update_details()

    def update_position(self):
        count = self.gallery.model().rowCount()
        current = self.gallery.currentIndex().row() + 1
        self.position.setText(f"{current} / {count}" if count else "")
        self.previous.setEnabled(count > 1)
        self.next.setEnabled(count > 1)

    def update_details(self):
        item = self.state.selected
        number = self.state.number
        if not item:
            for value in self.values.values():
                value.setText("—")
            return
        info = {
            "filename": item.path.name, "class": self.state.t(item.category),
            "resolution": f"{item.width} × {item.height} px", "channels": f"{item.channels} (RGB)",
            "size": number(item.size / 1024, 1) + " KiB", "partition": self.state.t(item.partition),
            "mean": number(item.mean, 2), "contrast": number(item.contrast, 2),
            "entropy": number(item.entropy, 3), "edges": number(item.edges * 100, 2) + "%",
        }
        for key, text in info.items():
            self.values[key].setText(text)

    def translate(self):
        t = self.state.t
        for key, widget in self.labels.items():
            widget.setText(t(key))
        with QSignalBlocker(self.classes):
            for i in range(self.classes.count()):
                self.classes.setItemText(i, t(self.classes.itemData(i)))
        self.classes.setAccessibleName(t("class"))
        self.search.setPlaceholderText(t("search"))
        self.count.setText(self.state.number(self.gallery.model().rowCount()))
        self.fit.setText(" " + t("fit"))
        for name in ("previous", "next", "reset", "zoom_in", "zoom_out"):
            getattr(self, name).setToolTip(t(name))
        self.canvas.update()
        self.update_details()
