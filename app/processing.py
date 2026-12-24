"""Stüdyoların ortak RGB verisini ve arka planda çalışan tek görüntü işlemlerini yönetir."""

import json
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThreadPool, Signal, Slot

from src.dataset import read_image
from src.experiments import benchmark_filter, noise_levels
from src.metrics import calculate_quality_improvement, calculate_quality_metrics
from src.noise import generate_noisy_image

from .data import ROOT


def settings(name):
    return json.loads((ROOT / "config" / name).read_text(encoding="utf-8"))


CONFIG = settings("experiment_config.json")
LEVELS = noise_levels(CONFIG)
PRESETS = {
    (row["noise_type"], row["noise_level"]): row["filters"]
    for row in settings("optimized_parameters_v1.json")["conditions"]
}


@dataclass(frozen=True)
class NoiseSettings:
    kind: str
    level: float
    seed: int
    repetition: int = 0


@dataclass
class Result:
    pixels: np.ndarray
    metrics: dict
    difference: np.ndarray
    time_ms: float | None = None
    improvement: dict | None = None


def measure(original, pixels):
    pixels.setflags(write=False)
    quality = calculate_quality_metrics(original, pixels, CONFIG["metrics"])
    return Result(pixels, quality, cv2.absdiff(original, pixels))


def generate(original, image_id, options):
    pixels = generate_noisy_image(
        original, image_id, options.kind, options.level,
        {**CONFIG, "random_seed": options.seed}, options.repetition,
    )
    return measure(original, pixels)


def denoise(original, noisy, method, parameters):
    pixels, times = benchmark_filter(noisy.pixels, method, parameters, CONFIG["benchmark"])
    result = measure(original, pixels)
    result.time_ms = times["time_median_ms"]
    result.improvement = calculate_quality_improvement(noisy.metrics, result.metrics)
    return result


def histogram(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()


class StudioSession(QObject):
    updated = Signal()
    finished = Signal(int, object)

    def __init__(self, parent):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.finished.connect(self.complete)
        self.version = 0
        self.record = self.original = None
        self.options = self.noisy = self.filtered = None
        self.compared = self.comparison_params = self.single_params = None
        self.after_noise = None
        self.busy = self.error = None

    def select(self, record):
        self.record = record
        self.original = None
        if record:
            try:
                self.original = read_image(record.path)
                self.original.setflags(write=False)
            except ValueError:
                pass
        self.clear_noise()

    def clear_noise(self):
        self.options = self.noisy = None
        self.compared = self.comparison_params = self.after_noise = None
        self.clear_filter()

    def clear_filter(self):
        self.version += 1
        self.busy = self.error = self.filtered = None
        self.single_params = None
        self.updated.emit()

    def start_noise(self, options, then=None):
        if self.original is None or self.busy:
            return
        self.options = options
        self.compared = self.comparison_params = self.single_params = None
        self.after_noise = then
        self.noisy = self.filtered = None
        self.submit("noise", partial(generate, self.original, self.record.image_id, options))

    def start_filter(self, method, parameters):
        if self.noisy is None or self.busy:
            return
        self.filtered = None
        self.single_params = {method: parameters.copy()}
        self.submit("denoising", partial(denoise, self.original, self.noisy, method, parameters.copy()))

    def compare(self, parameters):
        if self.noisy is None or self.busy:
            return
        original, noisy = self.original, self.noisy
        params = {name: values.copy() for name, values in parameters.items()}
        self.compared = None
        self.comparison_params = params
        # Aynı salt okunur dizi üzerinde süreleri sırayla ölç.
        self.submit("comparison", lambda: {
            name: denoise(original, noisy, name, values) for name, values in params.items()
        })

    def submit(self, stage, operation):
        self.version += 1
        version = self.version
        self.busy, self.error = stage, None
        self.updated.emit()

        def run():
            try:
                result = operation()
            except Exception as exc:
                result = exc
            self.finished.emit(version, result)

        self.pool.start(run)

    @Slot(int, object)
    def complete(self, version, result):
        # Bu sırada başka bir görüntü veya ayar seçildiyse eski sonucu yayımlama.
        if version != self.version:
            return
        stage, self.busy = self.busy, None
        if isinstance(result, Exception):
            self.error = str(result)
        elif stage == "noise":
            self.noisy = result
        elif stage == "comparison":
            self.compared = result
        else:
            self.filtered = result
        self.updated.emit()
        if stage == "noise":
            follow, self.after_noise = self.after_noise, None
            if follow and self.noisy is not None and version == self.version:
                follow()
