"""Gürültü ve filtre denetimleri ile deney koşuluna bağlı hazır ayarlar."""

from PySide6.QtCore import QLocale, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QDoubleSpinBox, QHBoxLayout, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from .icons import FILTER_COLORS, TEAL, icon
from .processing import CONFIG, LEVELS, PRESETS, NoiseSettings
from .widgets import button, combo, label, panel


class OddSpin(QSpinBox):
    def validate(self, text, pos):
        status, text, pos = super().validate(text, pos)
        if status == QValidator.Acceptable and self.valueFromText(text) % 2 == 0:
            status = QValidator.Intermediate
        return status, text, pos


class Parameter(QWidget):
    changed = Signal()

    def __init__(self, key, low, high, step):
        super().__init__()
        self.key = key
        layout = QVBoxLayout(self)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title = label("", "secondary")
        layout.addWidget(self.title)
        row = QHBoxLayout()
        row.setSpacing(9)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimumWidth(54)
        self.slider.setRange(0, round((high - low) / step))
        if step == 2:
            self.spin = OddSpin()
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(1)
        self.spin.setRange(low, high)
        self.spin.setSingleStep(step)
        self.spin.setKeyboardTracking(False)
        self.spin.setButtonSymbols(QSpinBox.NoButtons)
        self.spin.setAlignment(Qt.AlignCenter)
        self.spin.setFixedWidth(53 if step == 2 else 65)
        self.slider.valueChanged.connect(lambda n: self.spin.setValue(low + step * n))
        self.spin.valueChanged.connect(self.edited)
        row.addWidget(self.slider, 1)
        row.addWidget(self.spin)
        layout.addLayout(row)

    def edited(self, value):
        with QSignalBlocker(self.slider):
            self.slider.setValue(round((value - self.spin.minimum()) / self.spin.singleStep()))
        self.changed.emit()

    def set_value(self, value):
        with QSignalBlocker(self):
            self.spin.setValue(value)

    def translate(self, state):
        self.title.setText(state.t(self.key))
        self.setToolTip(state.t(self.key + "_tip"))
        self.spin.setLocale(QLocale(state.language))
        self.spin.setAccessibleName(self.title.text())
        self.slider.setAccessibleName(self.title.text())


def field(layout, control):
    column = QVBoxLayout()
    column.setSpacing(4)
    title = label("", "secondary")
    column.addWidget(title)
    column.addWidget(control)
    layout.addLayout(column)
    return title


def translate_options(box, state, names):
    with QSignalBlocker(box):
        for i, key in enumerate(names):
            box.setItemText(i, state.t(key))


class Parameters(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.session = state.studio
        self.card = panel()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.card)
        self.layout_box = QVBoxLayout(self.card)
        self.layout_box.setContentsMargins(14, 10, 14, 10)
        self.row = QHBoxLayout()
        self.row.setSpacing(15)
        self.layout_box.addLayout(self.row)
        self.submit = button("play", "primary", "#062925")
        self.choice = combo()
        self.choice_title = field(self.row, self.choice)

    def add_submit(self):
        self.row.addWidget(self.submit, 0, Qt.AlignBottom)


class NoiseParameters(Parameters):
    def __init__(self, state):
        super().__init__(state)
        self.choice.setFixedWidth(198)
        self.fields = {}
        for kind in LEVELS:
            self.choice.addItem(icon(kind, TEAL), "", kind)
            control = Parameter("sigma", 0, 100, .1) if kind == "gaussian" else Parameter("density", 0, 50, .1)
            self.fields[kind] = control
            self.row.addWidget(control, 1)
            control.changed.connect(self.edit)

        levels = QVBoxLayout()
        levels.setSpacing(4)
        self.quick = label("", "secondary")
        levels.addWidget(self.quick)
        chips = QHBoxLayout()
        chips.setSpacing(4)
        self.chips = []
        for i in range(5):
            chip = button(role="chip")
            chip.setFixedSize(39, 35)
            chip.setCheckable(True)
            chip.clicked.connect(lambda checked, index=i: self.set_level(index))
            chips.addWidget(chip)
            self.chips.append(chip)
        levels.addLayout(chips)
        self.row.addLayout(levels)
        self.seed = QSpinBox()
        self.seed.setButtonSymbols(QSpinBox.NoButtons)
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setFixedWidth(105)
        self.seed.setAlignment(Qt.AlignCenter)
        self.seed_title = field(self.row, self.seed)
        self.add_submit()
        self.reset()
        self.choice.currentIndexChanged.connect(self.edit)
        self.seed.valueChanged.connect(self.edit)
        self.submit.clicked.connect(lambda: self.generate(False))

    @property
    def kind(self):
        return self.choice.currentData()

    def set_level(self, index):
        self.fields[self.kind].spin.setValue(self.levels()[index])
        self.update_chips()

    def levels(self):
        factor = 1 if self.kind == "gaussian" else 100
        return [round(x * factor) for x in LEVELS[self.kind]]

    def update_chips(self):
        value = self.fields[self.kind].spin.value()
        for chip, n in zip(self.chips, self.levels()):
            chip.setText(str(n) + ("%" if self.kind == "salt_pepper" else ""))
            chip.setChecked(value == n)

    def edit(self):
        for kind, control in self.fields.items():
            control.setVisible(kind == self.kind)
        self.update_chips()
        self.session.clear_noise()

    def reset(self):
        prefs = self.state.prefs
        with QSignalBlocker(self.choice), QSignalBlocker(self.seed):
            self.choice.setCurrentIndex(self.choice.findData(prefs["kind"]))
            self.seed.setValue(prefs["seed"])
        for kind, field in self.fields.items():
            field.set_value(prefs[kind])
        self.edit()

    def generate(self, new):
        level = self.fields[self.kind].spin.value()
        if self.kind == "salt_pepper":
            level = round(level / 100, 3)
        previous = self.session.options
        repetition = previous.repetition + 1 if new and previous else 0
        self.session.start_noise(NoiseSettings(self.kind, level, self.seed.value(), repetition))

    def translate(self):
        t = self.state.t
        self.choice_title.setText(t("noise_type"))
        translate_options(self.choice, self.state, ["noise_choice_" + name for name in LEVELS])
        for control in self.fields.values():
            control.translate(self.state)
        self.seed_title.setText(t("seed"))
        self.seed.setToolTip(t("seed_tip"))
        self.quick.setText(t("quick"))
        self.submit.setText(" " + t("make_noise"))
        self.submit.setToolTip(t("generate_tip"))


class FilterParameters(Parameters):
    def __init__(self, state):
        super().__init__(state)
        self.condition = None
        self.choice.setFixedWidth(169)
        for method in CONFIG["filters"]:
            self.choice.addItem(icon("methods", FILTER_COLORS[method]), "", method)
        self.preset = combo()
        self.preset.setFixedWidth(158)
        for key in ("default", "psnr", "ssim", "balanced", "custom"):
            self.preset.addItem("", key)
        self.preset_title = field(self.row, self.preset)
        self.preset.setCurrentIndex(self.preset.findData(state.prefs["mode"]))
        self.fields = {}
        for key, bounds in {
            "kernel_size": (3, 31, 2), "diameter": (3, 31, 2),
            "sigma_x": (.1, 10, .1), "sigma_y": (.1, 10, .1),
            "sigma_color": (.1, 255, .1), "sigma_space": (.1, 50, .1),
        }.items():
            control = Parameter(key, *bounds)
            control.changed.connect(self.edit)
            self.fields[key] = control
            self.row.addWidget(control, 1)
        self.add_submit()
        self.note = label("", "muted")
        self.layout_box.addWidget(self.note)
        self.choice.currentIndexChanged.connect(self.switch_method)
        self.preset.currentIndexChanged.connect(self.load_mode)
        self.submit.clicked.connect(self.apply_filter)
        self.switch_method()

    @property
    def method(self):
        return self.choice.currentData()

    def options(self):
        return {key: self.fields[key].spin.value() for key in CONFIG["filters"][self.method]}

    def update_condition(self):
        noise = self.session.options
        condition = (noise.kind, noise.level) if self.session.noisy is not None else None
        if condition == self.condition and condition is not None:
            return
        self.condition = condition
        available = condition in PRESETS
        for index in range(1, 4):
            self.preset.model().item(index).setEnabled(available)
        self.note.setVisible(condition is not None and not available)
        if condition is not None:
            if not available and self.preset.currentIndex() in (1, 2, 3):
                with QSignalBlocker(self.preset):
                    self.preset.setCurrentIndex(0)
            self.fill_values()

    def switch_method(self):
        for name, control in self.fields.items():
            control.setVisible(name in CONFIG["filters"][self.method])
        if self.preset.currentData() == "custom":
            with QSignalBlocker(self.preset):
                self.preset.setCurrentIndex(0)
        self.load_mode()

    def fill_values(self):
        mode = self.preset.currentData()
        if mode == "custom":
            return
        values = CONFIG["filters"][self.method]
        if mode != "default" and self.condition in PRESETS:
            values = PRESETS[self.condition][self.method][mode]["parameters"]
        for key, value in values.items():
            self.fields[key].set_value(value)

    def load_mode(self):
        self.fill_values()
        self.session.clear_filter()

    def edit(self):
        with QSignalBlocker(self.preset):
            self.preset.setCurrentIndex(self.preset.findData("custom"))
        self.session.clear_filter()

    def reset(self):
        with QSignalBlocker(self.preset):
            self.preset.setCurrentIndex(0)
        self.load_mode()

    def apply_filter(self):
        self.session.start_filter(self.method, self.options())

    def translate(self):
        t = self.state.t
        self.choice_title.setText(t("filter"))
        self.preset_title.setText(t("preset"))
        translate_options(self.choice, self.state, ["filter_" + key for key in CONFIG["filters"]])
        translate_options(self.preset, self.state, ["default", "psnr", "ssim_mode", "balanced_mode", "custom"])
        for control in self.fields.values():
            control.translate(self.state)
        self.submit.setText(" " + t("apply"))
        self.note.setText(t("unoptimized"))
