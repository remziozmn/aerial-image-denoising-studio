"""Deney yapılandırmasından bağımsız, kalıcı kullanıcı tercihleri."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QLineEdit, QMessageBox, QSpinBox, QWidget,
)

from .controls import MODES, NOISES, action, box, caption, card, choose, select
from .i18n import DEFAULTS, PAGES
from .widgets import badge, button, label

ABOUT = ("About Application", "Uygulama Hakkında")
RESET = ("Reset to Defaults", "Varsayılana Dön")
VERSION = "1.0.0"
YES_NO = {1: ("On", "Açık"), 0: ("Off", "Kapalı")}


class Settings(QWidget):
    def __init__(self, window):
        super().__init__()
        self.host, self.state = window, window.state
        self.editors = {}
        outer = box(self, margin=18, gap=12)
        grid = QGridLayout()
        grid.setSpacing(14)
        outer.addLayout(grid, 1)
        for index, (title, symbol, fields) in enumerate([
            (("General", "Genel"), "settings", [
                ("language", ("Language", "Dil"), {"en": "English", "tr": "Türkçe"}),
                ("theme", ("Theme", "Tema"), {"dark": ("Dark", "Koyu"), "light": ("Light", "Açık")}),
                ("remember", ("Remember last image", "Son görüntüyü hatırla"), YES_NO),
                ("startup", ("Startup page", "Başlangıç sayfası"), PAGES)]),
            (("Image viewer", "Görüntüleyici"), "images", [
                ("zoom", ("Default zoom", "Varsayılan yakınlaştırma"), {"fit": "fit", "actual": "100%"}),
                ("sync", ("Synchronized zoom", "Eşzamanlı yakınlaştırma"), YES_NO),
                ("smooth", ("Interpolation", "Enterpolasyon"), {1: ("Smooth", "Yumuşak"), 0: ("Nearest pixel", "En yakın piksel")}),
                ("info", ("Image information", "Görüntü bilgisi"), YES_NO)]),
            (("Experiment defaults", "Deney varsayılanları"), "methods", [
                ("kind", "noise_type", NOISES), ("level", ("Noise level", "Gürültü düzeyi"), None),
                ("seed", "seed", None), ("mode", "preset", MODES)]),
            (("Export", "Dışa aktarma"), "export", [
                ("directory", ("Save folder", "Kayıt klasörü"), None),
                ("format", ("Image format", "Görüntü biçimi"), ["PNG", "TIFF"]),
                ("dpi", ("Chart resolution", "Grafik çözünürlüğü"), {n: f"{n} DPI" for n in (150, 300, 600)})])
        ]):
            frame, layout = card(margin=13, gap=6)
            grid.addWidget(frame, index // 2, index % 2)
            header = box(horizontal=True)
            header.addWidget(badge(symbol, "#2DD4BF", 33))
            header.addWidget(caption(self.state, title, "heading"), 1)
            layout.addLayout(header)
            for key, name, choices in fields:
                row = box(horizontal=True, gap=8)
                row.addWidget(caption(self.state, name), 4)
                if choices:
                    control = choose(self.state, choices)
                    control.currentIndexChanged.connect(lambda i, k=key: self.save(k))
                elif key == "directory":
                    control = QLineEdit()
                    control.setReadOnly(True)
                else:
                    control = QSpinBox() if key == "seed" else QDoubleSpinBox()
                    control.setRange(0, 2147483647 if key == "seed" else 100)
                    if key == "level":
                        control.setDecimals(1)
                    control.setKeyboardTracking(False)
                    control.valueChanged.connect(lambda v, k=key: self.save(k))
                self.editors[key] = control
                row.addWidget(control, 5)
                if key == "directory":
                    browse = button("explorer")
                    browse.clicked.connect(self.browse)
                    row.addWidget(browse)
                layout.addLayout(row)
            layout.addStretch()
        buttons = box(horizontal=True)
        buttons.addWidget(label("Aerial Image Denoising Studio    v" + VERSION, "muted"))
        buttons.addStretch()
        buttons.addWidget(action(self.state, RESET, self.reset, "reset"))
        buttons.addWidget(action(self.state, ABOUT, self.about, "details"))
        outer.addLayout(buttons)
        self.state.preferences_changed.connect(self.restore)
        self.restore()

    def save(self, key):
        control = self.editors[key]
        if key in ("level", "seed"):
            value = control.value()
        else:
            value = control.currentData()
        if key == "level":
            key = self.state.prefs["kind"]
        if isinstance(DEFAULTS[key], bool):
            value = bool(value)
        self.state.change(key, value)

    def restore(self, *_):
        prefs = self.state.prefs
        for key, widget in self.editors.items():
            with QSignalBlocker(widget):
                if key == "level":
                    gaussian = prefs["kind"] == "gaussian"
                    widget.setMaximum(100 if gaussian else 50)
                    widget.setPrefix("σ " if gaussian else "")
                    widget.setSuffix("" if gaussian else "%")
                    widget.setValue(prefs[prefs["kind"]])
                elif key == "seed":
                    widget.setValue(prefs[key])
                elif key == "directory":
                    widget.setText(prefs[key])
                    widget.setToolTip(prefs[key])
                else:
                    select(widget, int(prefs[key]) if isinstance(prefs[key], bool) else prefs[key])

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, self.state.t(("Export folder", "Kayıt klasörü")), self.state.prefs["directory"])
        if path:
            self.state.change("directory", path)

    def reset(self):
        t = self.state.t
        if QMessageBox.question(self, t(RESET), t(("Restore all interface preferences?", "Tüm arayüz tercihleri sıfırlansın mı?"))) == QMessageBox.Yes:
            for key, value in DEFAULTS.items():
                self.state.change(key, value)
            self.restore()

    def about(self):
        t = self.state.t
        dialog = QDialog(self)
        dialog.setWindowTitle(t(ABOUT))
        dialog.resize(535, 390)
        layout = box(dialog, margin=25, gap=14)
        layout.addWidget(badge("logo", "#2DD4BF"))
        layout.addWidget(label("Aerial Image Denoising Studio   v" + VERSION, "score"))
        info = label(t(("Inspect aerial imagery, simulate noise and compare denoising filters against a known original.",
                        "Hava görüntülerini inceleyin, gürültü ekleyin ve filtreleri bilinen orijinal görüntüyle karşılaştırın.")), "secondary")
        info.setWordWrap(True)
        layout.addWidget(info)
        data = self.host.data
        layout.addWidget(label(f"UC Merced Land Use   ·   {len(data.images)} {t(('images', 'görüntü'))}   ·   {len(data.classes)} {t(('classes', 'sınıf'))}"))
        layout.addWidget(label("   ·   ".join(t(n) for n in NOISES.values())))
        layout.addWidget(label("   ·   ".join(t(n) for n in ("filter_gaussian", "filter_median", "filter_bilateral"))))
        layout.addWidget(label("MSE   ·   PSNR   ·   SSIM"))
        layout.addWidget(label("Python · PySide6 · OpenCV · NumPy · scikit-image · Matplotlib", "muted"))
        layout.addWidget(action(self.state, ("Close", "Kapat"), dialog.accept), 0, Qt.AlignRight)
        dialog.exec()
