"""Tek gürültü örneğinde üç filtreyi ve eşlenmiş ayrıntıları karşılaştırır."""

import cv2
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QGridLayout, QStackedWidget, QWidget

from .controls import METHODS, MODES, NoiseInput, Table, action, box, caption, card, choose, field, select
from .icons import TEAL
from .measurements import value_text
from .parameters import Parameter
from .plots import Plot
from .processing import CONFIG, PRESETS, NoiseSettings
from .studio_view import ImagePane, ViewControls
from .widgets import button, label


VIEWS = {
    "grid": ("Grid view", "Izgara"),
    "pair": ("Side by side", "Yan yana"),
    "split": ("Split view", "Bölünmüş görünüm"),
    "maps": ("Difference maps", "Fark haritaları"),
    "table": ("Metrics", "Ölçümler"),
    "plots": ("Charts", "Grafikler"),
}
SOURCES = {"original": "original", "noisy": "noisy_image", **{k: k for k in METHODS}}
METRICS = {"psnr_db": "PSNR (dB)", "ssim": "SSIM", "time": ("Time (ms)", "Süre (ms)"),
           "delta_psnr_db": "ΔPSNR (dB)", "delta_ssim": "ΔSSIM"}
COMPARE = ("Compare All Filters", "Filtreleri Karşılaştır")


class Comparison(QWidget):
    def __init__(self, window):
        super().__init__()
        self.host, self.state = window, window.state
        self.session = self.state.studio
        self.previous_noise = None
        self.root = box(self, margin=14, gap=8)
        self.settings, head = card(True, 10, 12)
        self.root.addWidget(self.settings)
        self.input = NoiseInput(self.state, head, self.edit)
        modes = {**MODES, "custom": "custom"}
        self.preset = choose(self.state, modes, self.state.prefs["mode"], 158)
        field(head, self.state, "preset", self.preset)
        head.addStretch()
        self.reset = button("reset")
        self.reset.clicked.connect(self.defaults)
        self.new = button("random")
        self.new.clicked.connect(lambda: self.compare(True))
        self.go = action(self.state, COMPARE, lambda: self.compare(False), "play", True)
        for widget in (self.reset, self.new, self.go):
            head.addWidget(widget, 0, Qt.AlignBottom)
        self.build_custom()
        tools = box(horizontal=True, gap=6)
        self.root.addLayout(tools)
        self.collapse = button("methods")
        self.collapse.setCheckable(True)
        self.collapse.setChecked(True)
        self.collapse.clicked.connect(self.layout_view)
        tools.addWidget(self.collapse)
        self.view = choose(self.state, VIEWS, width=184)
        tools.addWidget(self.view)
        self.left = choose(self.state, SOURCES, "noisy", 164)
        self.right = choose(self.state, SOURCES, "bilateral", 164)
        self.metric_box = choose(self.state, METRICS, width=158)
        self.gain = choose(self.state, {i: f"{i}×" for i in (1, 2, 4, 8)}, 4, 70, "difference_tip")
        tools.addWidget(self.gain)
        self.panes = {name: ImagePane(self.state) for name in SOURCES}
        self.controls = ViewControls(self.state, list(self.panes.values()))
        self.region = button("evaluation_count")
        self.region.setCheckable(True)
        self.region.clicked.connect(self.roi)
        self.sample = label("", "muted")
        for widget in (self.left, self.right, self.metric_box):
            tools.addWidget(widget)
        tools.addWidget(self.sample)
        tools.addStretch()
        tools.addWidget(self.region)
        tools.addWidget(self.controls)
        self.message = label("", "secondary")
        self.root.addWidget(self.message)
        self.stack = QStackedWidget()
        self.root.addWidget(self.stack, 1)
        area = QWidget()
        self.grid = QGridLayout(area)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(9)
        self.stack.addWidget(area)
        self.summary, layout = card(margin=14, gap=5)
        layout.addWidget(caption(self.state, ("Performance leaders", "En iyi sonuçlar"), "heading"))
        self.leaders = []
        for key in ("PSNR", "SSIM", "MSE", ("Fastest", "En hızlı")):
            row = box(horizontal=True)
            row.addWidget(caption(self.state, key))
            row.addStretch()
            result = label("", "strong")
            self.leaders.append(result)
            row.addWidget(result)
            layout.addLayout(row)
        self.details = action(self.state, ("View metrics", "Ölçümleri göster"),
                              lambda: select(self.view, "table"), "analytics")
        layout.addWidget(self.details)
        self.table = Table(self.state)
        self.table.verticalHeader().setSectionResizeMode(self.table.verticalHeader().ResizeMode.Stretch)
        self.stack.addWidget(self.table)
        self.plot = Plot(self.state)
        self.stack.addWidget(self.plot)
        for widget in (self.view, self.left, self.right, self.metric_box, self.gain):
            widget.currentIndexChanged.connect(self.layout_view)
        self.preset.currentIndexChanged.connect(self.mode_changed)
        self.session.updated.connect(self.refresh)
        self.state.language_changed.connect(self.translate)
        self.edit()
        self.translate()

    def build_custom(self):
        self.custom, row = card(True, 10)
        self.root.addWidget(self.custom)
        self.method = choose(self.state, METHODS, width=140)
        field(row, self.state, "filter", self.method)
        self.custom_fields = {}
        ranges = {"kernel_size": (3, 31, 2), "diameter": (3, 31, 2),
                  "sigma_x": (.1, 10, .1), "sigma_y": (.1, 10, .1),
                  "sigma_color": (.1, 255, .1), "sigma_space": (.1, 50, .1)}
        for method, params in CONFIG["filters"].items():
            self.custom_fields[method] = {}
            for key, value in params.items():
                control = Parameter(key, *ranges[key])
                control.set_value(value)
                control.changed.connect(self.invalidate)
                self.custom_fields[method][key] = control
                row.addWidget(control, 1)
        self.method.currentIndexChanged.connect(self.show_fields)
        self.show_fields()

    def show_fields(self):
        for name, fields in self.custom_fields.items():
            for control in fields.values():
                control.setVisible(name == self.method.currentData())

    def translate(self):
        t = self.state.t
        self.controls.translate()
        self.collapse.setToolTip(t("parameters"))
        self.reset.setToolTip(t("reset_params"))
        self.new.setToolTip(t(("New noise realization", "Yeni gürültü örneği")))
        self.region.setToolTip(t(("Drag a region to magnify it in all panes", "Tüm panellerde büyütmek için bir alan sürükleyin")))
        for fields in self.custom_fields.values():
            for control in fields.values():
                control.translate(self.state)
        self.refresh()

    def roi(self):
        if self.region.isChecked():
            self.controls.sync.setChecked(True)
        for pane in self.panes.values():
            pane.canvas.select_region = self.region.isChecked()

    def defaults(self):
        self.load_custom(CONFIG["filters"])
        select(self.preset, "default")
        self.invalidate()

    def load_custom(self, parameters):
        for method, params in parameters.items():
            for key, value in params.items():
                self.custom_fields[method][key].set_value(value)

    def parameters(self):
        mode = self.preset.currentData()
        if mode == "custom":
            return {name: {key: field.spin.value() for key, field in fields.items()}
                    for name, fields in self.custom_fields.items()}
        if mode == "default" or self.input.condition() not in PRESETS:
            return CONFIG["filters"]
        config = PRESETS[self.input.condition()]
        return {name: config[name][mode]["parameters"] for name in METHODS}

    def mode_changed(self):
        if self.preset.currentData() != "custom":
            self.load_custom(self.parameters())
        self.invalidate()

    def edit(self):
        enabled = self.input.condition() in PRESETS
        for i in (1, 2, 3):
            self.preset.model().item(i).setEnabled(enabled)
        if not enabled and self.preset.currentIndex() in (1, 2, 3):
            with QSignalBlocker(self.preset):
                select(self.preset, "default")
        self.mode_changed()

    def invalidate(self):
        self.session.compared = self.session.comparison_params = None
        self.layout_view()

    def compare(self, new=False):
        kind, level = self.input.condition()
        seed = self.input.seed.value()
        current = self.session.options
        same = current and (kind, level, seed) == (current.kind, current.level, current.seed)
        repetition = (current.repetition if same else 0) + int(new)
        options = NoiseSettings(kind, level, seed, repetition)
        params = self.parameters()
        self.host.ensure_noise(options, lambda: self.session.compare(params))

    def refresh(self):
        session = self.session
        if session.options and session.options != self.previous_noise:
            self.input.load(session.options)
            self.previous_noise = session.options
            self.edit()
        if not session.options:
            self.previous_noise = None
        self.settings.setEnabled(session.original is not None and not session.busy)
        self.custom.setEnabled(not session.busy)
        self.layout_view()

    def layout_view(self):
        session, t = self.session, self.state.t
        mode = self.view.currentData()
        pair = mode in ("pair", "split")
        pictures = mode not in ("table", "plots")
        results = session.compared or {}
        visible = self.collapse.isChecked()
        self.settings.setVisible(visible)
        self.custom.setVisible(visible and self.preset.currentData() == "custom")
        self.new.setEnabled(self.input.level.value() > 0)
        for widget in (self.left, self.right):
            widget.setVisible(pair)
        if pair and self.left.currentData() == self.right.currentData():
            other = self.right if self.sender() == self.left else self.left
            with QSignalBlocker(other):
                other.setCurrentIndex((other.currentIndex() + 1) % len(SOURCES))
        self.metric_box.setVisible(mode == "plots")
        self.gain.setVisible(mode == "maps")
        self.region.setVisible(pictures)
        self.controls.setVisible(pictures)
        self.controls.setEnabled(session.original is not None)
        self.sample.setVisible(not pair and mode != "plots")
        options = session.options
        pending = session.noisy and (options.kind, options.level, options.seed) != (*self.input.condition(), self.input.seed.value())
        self.sample.setText((t("sample") + f" {options.repetition + 1}") if session.noisy and not pending else "")
        self.message.setText(t("failed") if session.error else t("processing") if session.busy else
                             t("none") if not session.record else t("unoptimized") if self.input.condition() not in PRESETS
                             else t(COMPARE) if not results and not pictures else "")
        if pending and not self.message.text():
            self.message.setText(t(("Run comparison to apply the new noise settings.",
                                    "Yeni gürültü ayarlarını uygulamak için karşılaştırmayı çalıştırın.")))
        self.message.setVisible(bool(self.message.text()))
        self.message.setToolTip(session.error or "")
        self.stack.setCurrentIndex(1 if mode == "table" else 2 if mode == "plots" else 0)
        if mode == "table":
            self.show_table()
            return
        if mode == "plots":
            self.show_plot()
            return

        while self.grid.count():
            self.grid.takeAt(0)
        names = list(SOURCES)
        if pair:
            names = [self.left.currentData(), self.right.currentData()]
        elif mode == "maps":
            names = list(METHODS)
        if mode == "split":
            names = names[:1]
        pixels = {"original": session.original, "noisy": session.noisy.pixels if session.noisy and not pending else None}
        gain = self.gain.currentData()
        for key, result in results.items():
            pixels[key] = result.pixels
            if mode == "maps":
                pixels[key] = result.difference if gain == 1 else cv2.convertScaleAbs(result.difference, alpha=gain)
        for name, pane in self.panes.items():
            pane.setVisible(name in names)
            if name not in names:
                continue
            i = names.index(name)
            self.grid.addWidget(pane, i // 3, i % 3)
            title = SOURCES[name]
            message = "processing" if session.busy else "need_generate" if name == "noisy" else "apply"
            tag = f"|Δ RGB|  ·  {gain}×" if mode == "maps" else ""
            if name in results and mode != "maps":
                tag = value_text(self.state, results[name].metrics["psnr_db"]) + " dB"
            pane.display(title, pixels.get(name), tag, TEAL if name == "original" else self.state.color(name), message)
            pane.canvas.secondary = QImage()
            if mode == "split":
                from .data import rgb_image
                right = self.right.currentData()
                pane.title.setText(t(title) + "   /   " + t(SOURCES[right]))
                if pixels.get(right) is not None:
                    pane.canvas.secondary = rgb_image(pixels[right])
                    pane.canvas.split_names = (title, SOURCES[right])
                else:
                    self.message.setText(t(COMPARE))
                    self.message.show()
        self.summary.setVisible(mode == "grid")
        if mode == "grid":
            self.grid.addWidget(self.summary, 1, 2)
            for widget, metric in zip(self.leaders, ("psnr_db", "ssim", "mse", "time")):
                if not results:
                    widget.setText("—")
                    continue
                values = {k: r.time_ms if metric == "time" else r.metrics[metric] for k, r in results.items()}
                best = (min if metric in ("time", "mse") else max)(values, key=values.get)
                widget.setText(t(best) + "   " + value_text(self.state, values[best], 4 if metric in ("time", "ssim") else 2))
                widget.setStyleSheet(f"color: {self.state.color(best)}")
        for index in range(3):
            self.grid.setColumnStretch(index, int(index < len(names)))
        self.grid.setRowStretch(0, 1)
        self.grid.setRowStretch(1, int(mode == "grid"))
        self.controls.changed(self.panes[names[0]].canvas)
        self.controls.show_zoom()

    def show_table(self):
        results = self.session.compared
        rows, winners = [], set()
        if results:
            raw = []
            for key, result in {"noisy": self.session.noisy, **results}.items():
                gain = result.improvement or {}
                nums = [result.metrics[m] for m in ("mse", "psnr_db", "ssim")]
                nums.extend([gain.get("delta_psnr_db"), gain.get("delta_ssim"), result.time_ms])
                raw.append(nums)
                rows.append([self.state.t(key)] + [value_text(self.state, v, d, i in (3, 4))
                            for i, (v, d) in enumerate(zip(nums, (2, 2, 4, 2, 4, 4)))])
            for j, column in enumerate(zip(*raw)):
                values = [v for v in column if v is not None]
                if values:
                    best = (min if j in (0, 5) else max)(values)
                    winners.update((i, j + 1) for i, v in enumerate(column) if v == best)
        self.table.fill([("Method", "Yöntem"), "MSE", "PSNR (dB)", "SSIM", "ΔPSNR", "ΔSSIM", METRICS["time"]],
                        rows, winners, ["noisy", *METHODS])

    def show_plot(self):
        import math
        results = self.session.compared
        if not results:
            self.plot.figure.clear()
            self.plot.draw_idle()
            return
        metric = self.metric_box.currentData()
        values = {}
        for key, result in {"noisy": self.session.noisy, **results}.items():
            value = result.time_ms if metric == "time" else result.metrics.get(metric, (result.improvement or {}).get(metric))
            if value is not None and math.isfinite(value):
                values[key] = value
        if not values:
            self.message.setText(self.state.t(("No finite values. See Metrics.", "Sonlu değer yok. Ölçümlere bakın.")))
            self.message.show()
            self.plot.figure.clear()
            self.plot.draw_idle()
            return
        self.plot.bars(METRICS[metric], list(values), list(values.values()), 4 if metric in ("ssim", "delta_ssim", "time") else 2)
