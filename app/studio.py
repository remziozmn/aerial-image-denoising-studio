"""Gürültü ekleme ve filtreleme sayfalarının ortak çalışma alanı."""

import cv2
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from .icons import FILTER_COLORS, MUTED
from .measurements import FilterScores, Histogram, NoiseScores, level_text
from .parameters import FilterParameters, NoiseParameters
from .studio_view import ImagePane, ViewControls
from .widgets import button, combo, label


class Studio(QWidget):
    def __init__(self, state, filtering=False):
        super().__init__()
        self.state = state
        self.session = state.studio
        self.filtering = filtering
        self.params = FilterParameters(state) if filtering else NoiseParameters(state)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        layout.addWidget(self.params)
        self.panes = [ImagePane(state) for _ in range(3 if filtering else 2)]
        self.comparison = ImagePane(state) if filtering else None
        views = self.panes + ([self.comparison] if filtering else [])
        self.controls = ViewControls(state, views)
        layout.addLayout(self.make_toolbar())
        self.status = label("", "secondary")
        layout.addWidget(self.status)
        images = QHBoxLayout()
        images.setSpacing(12)
        for pane in views:
            images.addWidget(pane, 1)
        layout.addLayout(images, 1)
        self.scores = FilterScores(state) if filtering else NoiseScores(state)
        layout.addWidget(self.scores)
        if not filtering:
            self.histogram = Histogram(state)
            layout.addWidget(self.histogram)
        self.session.updated.connect(self.refresh)
        self.state.language_changed.connect(self.translate)
        self.translate()

    def make_toolbar(self):
        row = QHBoxLayout()
        row.setSpacing(7)
        self.toggle = button("methods")
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.toggled.connect(self.params.setVisible)
        self.reset = button("reset")
        self.reset.clicked.connect(self.params.reset)
        row.addWidget(self.toggle)
        row.addWidget(self.reset)
        if not self.filtering:
            self.realize = button("random", "fit")
            self.realize.clicked.connect(lambda: self.params.generate(True))
            row.addWidget(self.realize)
        self.alternate = button("comparison" if self.filtering else "analytics", "fit")
        self.alternate.setCheckable(True)
        self.difference = button("difference", "fit")
        self.difference.setCheckable(True)
        self.alternate.clicked.connect(self.switch_view)
        self.difference.clicked.connect(self.switch_view)
        row.addWidget(self.alternate)
        row.addWidget(self.difference)
        self.gain = combo()
        self.gain.setFixedWidth(67)
        for factor in (1, 2, 4, 8):
            self.gain.addItem(f"{factor}×", factor)
        self.gain.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.gain)
        row.addStretch()
        row.addWidget(self.controls)
        return row

    def switch_view(self):
        if self.filtering and self.sender().isChecked():
            other = self.alternate if self.sender() == self.difference else self.difference
            other.setChecked(False)
        self.refresh()

    def translate(self):
        t = self.state.t
        self.params.translate()
        self.toggle.setToolTip(t("parameters"))
        self.reset.setToolTip(t("reset_params" if self.filtering else "noise_reset"))
        if not self.filtering:
            self.realize.setText(" " + t("new_realization"))
            self.realize.setToolTip(t("realization_tip"))
        self.alternate.setText(" " + t("before_after" if self.filtering else "histogram"))
        self.alternate.setToolTip(t("drag" if self.filtering else "hist_tip"))
        self.difference.setText(" " + t("difference"))
        self.difference.setToolTip(t("difference_tip"))
        self.gain.setToolTip(t("difference_tip"))
        self.controls.translate()
        self.refresh()

    def refresh(self):
        session = self.session
        t = self.state.t
        ready = session.noisy is not None
        result = session.filtered if self.filtering else session.noisy
        if self.filtering:
            self.params.update_condition()
        else:
            self.realize.setEnabled(ready and session.options.level > 0 and not session.busy)
        self.params.setEnabled(not session.busy and (ready if self.filtering else session.original is not None))
        self.reset.setEnabled(self.params.isEnabled())
        self.controls.setEnabled(session.original is not None)
        message = ""
        if session.error:
            message = t("failed")
        elif session.original is None:
            message = t("unavailable" if session.record else "none")
        elif self.filtering and not ready and not session.busy:
            message = t("need_noise")
        self.status.setVisible(bool(message))
        self.status.setText(message)
        self.status.setToolTip(session.error or "")

        for switch in (self.difference, self.alternate):
            switch.setEnabled(result is not None)
            if not result:
                switch.setChecked(False)
        show_difference = self.difference.isChecked()
        self.gain.setVisible(show_difference)
        compare = self.filtering and self.alternate.isChecked()
        for pane in self.panes:
            pane.setVisible(not compare)
        if self.filtering:
            self.comparison.setVisible(compare)
        else:
            self.histogram.setVisible(self.alternate.isChecked())
            if self.alternate.isChecked():
                self.histogram.refresh()

        dims = f"{session.record.width} × {session.record.height}" if session.record else ""
        self.panes[0].display("original", session.original, dims)
        noise_tag = ""
        if ready:
            options = session.options
            noise_tag = t(options.kind + "_noise") + "  ·  " + level_text(self.state)
            if not self.filtering:
                noise_tag += f"   ·   {t('sample')} {options.repetition + 1}"
        noise_hint = "processing" if session.busy == "noise" else "need_noise" if self.filtering else "need_generate"
        if self.filtering or not show_difference:
            self.panes[1].display("noisy_image", session.noisy.pixels if ready else None, noise_tag, MUTED, noise_hint)
        if self.filtering:
            method = self.params.method
            color = FILTER_COLORS[method]
            hint = "processing" if session.busy == "denoising" else "need_filter"
            if not show_difference:
                self.panes[2].display("filtered", result.pixels if result else None, t(method), color, hint)
            if compare:
                self.comparison.display("before_after", session.noisy.pixels, t("noisy") + "   |   " + t(method), color)
                self.comparison.canvas.secondary = self.panes[2].canvas.image
            else:
                self.comparison.display("before_after", None)
                self.comparison.canvas.secondary = QImage()
        if show_difference:
            factor = self.gain.currentData()
            pixels = result.difference if factor == 1 else cv2.convertScaleAbs(result.difference, alpha=factor)
            tag = "|Δ RGB|  ·  " + self.gain.currentText()
            self.panes[-1].display("difference", pixels, tag, "#60A5FA")

        focus = self.controls.active
        if compare:
            focus = self.comparison.canvas
        elif focus.image.isNull() or (self.filtering and focus == self.comparison.canvas):
            focus = self.panes[0].canvas
        self.controls.changed(focus)
        self.controls.show_zoom()
        self.scores.refresh()
