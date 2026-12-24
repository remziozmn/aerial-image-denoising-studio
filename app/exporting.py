"""Etkileşimli oturumu yeni dosyalara aktarır, deney dizinlerine yazmaz."""

import csv
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QLineEdit, QMessageBox,
)

from .controls import EXPORT, box, level_name
from .data import ROOT, full_dataset_roots
from .processing import CONFIG
from .widgets import button, combo, label


def output_directory(path):
    if not str(path).strip():
        raise ValueError("folder")
    folder = Path(path).expanduser().resolve()
    protected = [ROOT / name for name in ("data", "results", "config")]
    protected += [p for p in full_dataset_roots() if (p / "airplane").is_dir()]
    if any(folder.is_relative_to(p.resolve()) for p in protected):
        raise PermissionError(str(folder))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def new_file(path):
    # Özel oluşturma kipi aynı anda başlatılan iki aktarımda bile üzerine yazmayı engeller.
    for index in range(10000):
        candidate = path if not index else path.with_stem(f"{path.stem}_{index}")
        try:
            return candidate.open("xb")
        except FileExistsError:
            continue
    raise FileExistsError(str(path))


def new_folder(path):
    for index in range(10000):
        candidate = path if not index else path.with_name(f"{path.name}_{index}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(str(path))


def encode_image(rgb, suffix):
    valid, encoded = cv2.imencode(suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not valid:
        raise OSError(suffix)
    return encoded.tobytes()


class Snapshot:
    """İş başlarken ölçümlerle eşleşen pikselleri ve ayarları sabitler."""

    def __init__(self, session):
        record = session.record
        self.original = session.original
        self.noisy = session.noisy
        self.results = dict(session.compared or {})
        self.params = dict(session.comparison_params or {}) if self.results else {}
        if session.filtered:
            method, params = next(iter(session.single_params.items()))
            key = method if method not in self.results else method + "_studio"
            self.results[key] = session.filtered
            self.params[key] = params
        self.prefix = record.path.stem if record else "studio"
        options = session.options if self.noisy else None
        if options:
            level = level_name(options.kind, options.level).replace("σ ", "sigma").replace("%", "pct")
            self.prefix += f"_{options.kind}_{level}_s{options.seed}_r{options.repetition}"
        self.meta = {
            "filename": record.path.name if record else None, "image_id": record.image_id if record else None,
            "noise": asdict(options) if options else None, "noise_config": CONFIG["noise"],
            "filters": self.params, "methods": {key: key.split("_")[0] for key in self.params},
            "metrics_config": CONFIG["metrics"], "benchmark": CONFIG["benchmark"],
            "time_aggregation": "median_ms",
        }

    def rows(self, comparison=False):
        results = {"noisy": self.noisy, **self.results}
        for name, result in results.items():
            if result is None or (comparison and name.endswith("_studio")):
                continue
            gains = result.improvement or {}
            yield {
                "filename": self.meta["filename"], "method": name, **(self.meta["noise"] or {}),
                "parameters": json.dumps(self.params.get(name, {})), **result.metrics,
                "delta_psnr_db": gains.get("delta_psnr_db"), "delta_ssim": gains.get("delta_ssim"),
                "mse_reduction": gains.get("mse_reduction"), "median_time_ms": result.time_ms,
            }

    def figure(self):
        images = {"Original": self.original, "Noisy": self.noisy.pixels}
        images.update({name.replace("_", " ").title(): r.pixels for name, r in self.results.items()})
        columns = 3 if len(images) >= 3 else 2
        rows = (len(images) + columns - 1) // columns
        fig = Figure(figsize=(columns * 3, rows * 3.25), layout="constrained")
        FigureCanvasAgg(fig)
        for i, (name, pixels) in enumerate(images.items(), 1):
            ax = fig.add_subplot(rows, columns, i)
            ax.imshow(pixels, interpolation="nearest")
            ax.set_title(name, fontsize=11)
            ax.axis("off")
        return fig

    def write(self, folder, item, fmt, dpi, chart=None, chart_name="chart"):
        import io
        target = output_directory(folder)
        full = item == "experiment"
        if full:
            target = new_folder(target / self.prefix)
        suffix = ".tiff" if fmt == "TIFF" else ".png"
        saved = []

        def save(name, content, extension=suffix):
            with new_file(target / (self.prefix + "_" + name + extension)) as stream:
                stream.write(content)
                saved.append(Path(stream.name))

        def image(name, pixels):
            save(name, encode_image(pixels, suffix))

        def figure(fig, name, extension):
            stream = io.BytesIO()
            fig.savefig(stream, format=extension.lstrip("."), dpi=dpi, bbox_inches="tight", pad_inches=.18)
            save(name, stream.getvalue(), extension)

        if item == "chart":
            FigureCanvasAgg(chart)
            figure(chart, chart_name, ".pdf" if fmt == "PDF" else ".png")
            return saved
        if full or item == "original":
            image("original", self.original)
        if self.noisy and (full or item == "noisy"):
            image("noisy", self.noisy.pixels)
        for key, result in self.results.items():
            if full or item in ("filters", "image_" + key):
                image(key, result.pixels)
        if full or item == "maps":
            for key, result in {"noisy": self.noisy, **self.results}.items():
                if result:
                    image(key + "_difference", result.difference)
        if self.noisy and (full or item == "figure"):
            figure(self.figure(), "comparison", suffix)
        if self.noisy and (full or item in ("metrics", "comparison")):
            rows = list(self.rows(item == "comparison"))
            output = io.StringIO(newline="")
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
            save("comparison_results" if item == "comparison" else "metrics", output.getvalue().encode("utf-8-sig"), ".csv")
        if full or item == "parameters":
            save("parameters", json.dumps(self.meta, ensure_ascii=False, indent=2).encode("utf-8"), ".json")
        return saved


def current_chart(window):
    state = window.state
    if window.page == "analytics":
        page = window.analytics
        chart = page.partition if page.tab == "overview" else page.plot
        return deepcopy(chart.figure), page.tab
    if window.page == "comparison":
        window.comparison.show_plot()
        return deepcopy(window.comparison.plot.figure), window.comparison.metric_box.currentData()
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    ax = figure.subplots()
    if window.page == "dashboard":
        source = window.dashboard.chart
        for name in ("noisy", "gaussian", "median", "bilateral"):
            values = [float(source.rows[x][name][source.metric_key]) for x in source.levels]
            ax.plot(source.levels, values, marker="o", color=state.color(name), label=state.t(name))
        ax.set_xticks(source.levels, [source.level_text(n) for n in source.levels])
        ax.set_title(state.t(source.noise + "_noise") + "   ·   " + state.t("balanced"))
        ax.set_ylabel("SSIM" if source.metric_key == "mean_ssim" else "PSNR (dB)")
        name = source.noise + "_" + source.metric_key
    else:
        from .processing import histogram
        for key, pixels in (("original", state.studio.original), ("noisy_image", state.studio.noisy.pixels)):
            ax.plot(histogram(pixels), label=state.t(key))
        ax.set_title(state.t("hist_title"))
        name = "histogram"
    ax.legend()
    return figure, name


class ExportDialog(QDialog):
    finished_export = Signal(object)

    def __init__(self, window):
        super().__init__(window)
        self.host = window
        state = window.state
        self.t = state.t
        self.saving = False
        self.setWindowTitle(self.t(EXPORT))
        self.setMinimumWidth(510)
        self.snapshot = snap = Snapshot(state.studio)
        layout = box(self, margin=22, gap=12)
        layout.addWidget(label(self.t(EXPORT), "heading"))
        self.directory = QLineEdit(state.prefs["directory"])
        row = box(horizontal=True)
        row.addWidget(self.directory)
        browse = button("explorer")
        browse.clicked.connect(self.browse)
        row.addWidget(browse)
        layout.addLayout(row)
        self.item = combo()
        self.format = combo()
        self.dpi = combo()
        for n in (150, 300, 600):
            self.dpi.addItem(f"{n} DPI", n)
        self.dpi.setCurrentIndex(self.dpi.findData(state.prefs["dpi"]))
        chart_only = window.page in ("analytics", "dashboard")
        if not chart_only and snap.original is not None:
            self.item.addItem(self.t(("Current experiment", "Geçerli deney")), "experiment")
            self.item.addItem(self.t("original"), "original")
            if snap.noisy:
                self.item.addItem(self.t("noisy_image"), "noisy")
                for key in snap.results:
                    name = self.t(key.split("_")[0])
                    if key.endswith("_studio"):
                        name += " (Studio)"
                    self.item.addItem(self.t("filtered") + " · " + name, "image_" + key)
                if snap.results:
                    self.item.addItem(self.t(("All filter results", "Tüm filtre sonuçları")), "filters")
                self.item.addItem(self.t(("Difference maps", "Fark haritaları")), "maps")
                self.item.addItem(self.t(("Comparison figure", "Karşılaştırma görseli")), "figure")
                self.item.addItem(self.t(("Metrics CSV", "Ölçümler CSV")), "metrics")
                if state.studio.compared:
                    self.item.addItem(self.t(("Comparison results CSV", "Karşılaştırma sonuçları CSV")), "comparison")
            self.item.addItem(self.t(("Experiment settings JSON", "Deney ayarları JSON")), "parameters")
        if chart_only or (window.page == "comparison" and state.studio.compared) or (window.page == "noise" and snap.noisy):
            self.item.addItem(self.t(("Chart", "Grafik")), "chart")
        layout.addWidget(self.item)
        controls = box(horizontal=True)
        controls.addWidget(self.format)
        controls.addWidget(self.dpi)
        layout.addLayout(controls)
        self.status = label("", "secondary")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.save_button = button("export", "primary", "#062925")
        self.save_button.clicked.connect(self.start)
        layout.addWidget(self.save_button)
        self.item.currentIndexChanged.connect(self.update_formats)
        self.finished_export.connect(self.completed)
        self.update_formats()

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, self.t(EXPORT), self.directory.text())
        if path:
            self.directory.setText(path)

    def update_formats(self):
        item = self.item.currentData()
        self.format.clear()
        self.format.addItems(["PNG", "PDF"] if item == "chart" else ["PNG", "TIFF"])
        self.format.setCurrentText(self.host.state.prefs["format"])
        self.format.setVisible(item not in ("metrics", "parameters", "comparison"))
        self.dpi.setVisible(item in ("experiment", "chart", "figure"))
        self.status.setText(self.t(("Existing files are preserved. Matching names receive a numeric suffix.",
                                    "Mevcut dosyalar korunur. Aynı ad varsa sayısal ek kullanılır.")))
        self.save_button.setText(" " + self.t(("Export Current Experiment", "Geçerli Deneyi Kaydet") if item == "experiment" else EXPORT))

    def start(self):
        item = self.item.currentData()
        args = [self.directory.text(), item, self.format.currentText(), self.dpi.currentData()]
        if item == "chart":
            try:
                figure, title = current_chart(self.host)
                if not figure.axes:
                    raise ValueError(self.t(("No finite values", "Sonlu değer yok")))
                args += [figure, title]
                if self.host.page in ("analytics", "dashboard"):
                    self.snapshot.prefix = "UC_Merced"
            except Exception as exc:
                self.completed(exc)
                return
        self.saving = True
        self.setEnabled(False)
        self.status.setText(self.t("processing"))
        def write():
            try:
                result = self.snapshot.write(*args)
            except Exception as exc:
                result = exc
            self.finished_export.emit(result)
        QThreadPool.globalInstance().start(write)

    def reject(self):
        if not self.saving:
            super().reject()

    @Slot(object)
    def completed(self, result):
        self.saving = False
        self.setEnabled(True)
        if isinstance(result, Exception):
            self.status.setText(self.t(("Cannot save. Select a writable folder outside data, results and config.",
                                        "Kaydedilemedi. data, results ve config dışında yazılabilir bir klasör seçin.")) + " " + str(result))
            return
        path = result[0] if len(result) == 1 else result[0].parent
        QMessageBox.information(self, self.t(EXPORT), self.t(("Saved", "Kaydedildi")) + "\n" + str(path))
        self.accept()
