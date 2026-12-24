"""Sayfalarda ortak seçim, çeviri ve sonuç tablosu bileşenleri."""

from PySide6.QtCore import QLocale, QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHeaderView, QHBoxLayout, QTableWidget, QTableWidgetItem, QVBoxLayout

from .icons import FILTER_COLORS
from .widgets import button, combo, label, panel

METHODS = ("gaussian", "median", "bilateral")
NOISES = {"gaussian": "gaussian_noise", "salt_pepper": "salt_pepper_noise"}
MODES = {"default": "default", "psnr": "psnr", "ssim": "ssim_mode", "balanced": "balanced_mode"}
METRICS = {"mean_psnr_db": "PSNR (dB)", "mean_ssim": "SSIM", "mean_mse": "MSE",
           "mean_delta_psnr_db": "ΔPSNR (dB)", "mean_delta_ssim": "ΔSSIM"}
TIME = ("Median time (ms)", "Medyan süre (ms)")
EXPORT = ("Export Results", "Sonuçları Dışa Aktar")
ALL = ("All filters", "Tüm filtreler")


def box(parent=None, horizontal=False, margin=0, gap=10):
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(parent)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(gap)
    return layout


def card(horizontal=False, margin=16, gap=10):
    frame = panel()
    return frame, box(frame, horizontal, margin, gap)


def caption(state, text, role="secondary"):
    widget = label(state.t(text), role)
    state.language_changed.connect(lambda: widget.setText(state.t(text)))
    return widget


def action(state, text, callback, symbol=None, primary=False):
    widget = button(symbol, "primary" if primary else "fit", "#062925" if primary else "#94A3B8")
    def update():
        widget.setText((" " if symbol else "") + state.t(text))
    update()
    state.language_changed.connect(update)
    widget.clicked.connect(callback)
    return widget


def choose(state, choices, value=None, width=None, hint=None):
    widget = combo()
    widget.setMinimumContentsLength(2)
    widget.setSizeAdjustPolicy(widget.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    if width:
        widget.setFixedWidth(width)
    if not isinstance(choices, dict):
        choices = {key: key for key in choices}
    for key in choices:
        widget.addItem("", key)
    def update():
        with QSignalBlocker(widget):
            for index, name in enumerate(choices.values()):
                widget.setItemText(index, state.t(name))
            if hint:
                widget.setToolTip(state.t(hint))
    state.language_changed.connect(update)
    update()
    if value is not None:
        select(widget, value)
    return widget


def select(widget, value):
    index = widget.findData(value)
    if index >= 0:
        widget.setCurrentIndex(index)


def field(layout, state, text, control, stretch=0):
    column = box(gap=4)
    column.addWidget(caption(state, text, "muted"))
    column.addWidget(control)
    layout.addLayout(column, stretch)


def level_name(kind, level):
    return f"σ {level:g}" if kind == "gaussian" else f"{level * 100:g}%"


def params_text(state, params):
    return "   ·   ".join(f"{state.t(k)} {value:g}" for k, value in params.items())


class Table(QTableWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.setEditTriggers(self.EditTrigger.NoEditTriggers)
        self.setSelectionMode(self.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(32)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setMinimumSize(190, 75)

    def fill(self, headers, rows, highlights=(), colors=None):
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels([self.state.t(h) for h in headers])
        self.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                if (i, j) in highlights:
                    item.setBackground(QColor("#155E54"))
                    item.setForeground(QColor("#CCFBF1"))
                elif colors and j == 0 and colors[i] in FILTER_COLORS:
                    item.setForeground(QColor(self.state.color(colors[i])))
                self.setItem(i, j, item)


class NoiseInput:
    """Düzeyi arayüzde yüzde, hesaplamalarda oran olarak tutar."""

    def __init__(self, state, layout, callback, seed=True):
        from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox
        self.state = state
        self.callback = callback
        self.kind = choose(state, NOISES, state.prefs["kind"], 160)
        self.level = QDoubleSpinBox()
        self.level.setLocale(QLocale(state.language))
        state.language_changed.connect(lambda: self.level.setLocale(QLocale(state.language)))
        self.level.setDecimals(1)
        self.level.setKeyboardTracking(False)
        self.level.setFixedWidth(102)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(state.prefs["seed"])
        self.seed.setFixedWidth(118)
        self.seed.setKeyboardTracking(False)
        field(layout, state, "noise_type", self.kind)
        field(layout, state, ("Noise level", "Gürültü düzeyi"), self.level)
        if seed:
            field(layout, state, "seed", self.seed)
        else:
            self.seed.hide()
        self.configure()
        self.kind.currentIndexChanged.connect(self.switch)
        self.level.valueChanged.connect(callback)
        self.seed.valueChanged.connect(callback)

    def configure(self, value=None):
        kind = self.kind.currentData()
        gaussian = kind == "gaussian"
        with QSignalBlocker(self.level):
            self.level.setRange(0, 100 if gaussian else 50)
            self.level.setPrefix("σ " if gaussian else "")
            self.level.setSuffix("" if gaussian else "%")
            self.level.setValue(self.state.prefs[kind] if value is None else value * (1 if gaussian else 100))

    def switch(self):
        self.configure()
        self.callback()

    def condition(self):
        kind = self.kind.currentData()
        return kind, round(self.level.value() / (1 if kind == "gaussian" else 100), 3)

    def load(self, options):
        with QSignalBlocker(self.kind), QSignalBlocker(self.seed):
            select(self.kind, options.kind)
            self.configure(options.level)
            self.seed.setValue(options.seed)
