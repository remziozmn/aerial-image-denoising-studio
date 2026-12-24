"""Mevcut CSV dosyalarını okur ve yalnızca istenen görüntüyü açar."""

import csv
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from src.dataset import read_image


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
EVALUATION = ROOT / "results" / "evaluation" / "independent_evaluation_v1" / "metrics"


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    category: str
    width: int
    height: int
    channels: int
    size: int
    mean: float
    contrast: float
    entropy: float
    edges: float
    partition: str
    image_id: str


def load_inventory():
    partitions = {}
    for group in ("pilot", "evaluation", "excluded"):
        for row in read_rows(ROOT / "data" / "samples" / f"{group}_samples.csv"):
            partitions[row["image_id"]] = group
    stats = {r["image_id"]: r for r in read_rows(METRICS / "image_statistics.csv")}
    for row in read_rows(METRICS / "dataset_inventory.csv"):
        key = row["image_id"]
        values = stats[key]
        yield ImageRecord(
            ROOT / row["relative_path"], row["class_name"], int(row["width"]),
            int(row["height"]), int(row["channels"]), int(row["file_size_bytes"]),
            float(values["mean_intensity"]), float(values["std_intensity"]),
            float(values["shannon_entropy"]), float(values["edge_density"]),
            partitions[key], key,
        )


def full_dataset_roots():
    """Belirtilen yerel klasörü veya projenin standart veri yolunu dene."""
    selected = os.environ.get("UCMERCED_IMAGES")
    if selected:
        path = Path(selected).expanduser().resolve()
        return [path, path / "Images", path / "UCMerced_LandUse" / "Images"]
    return [ROOT / "data/raw/UCMerced_LandUse/Images", ROOT / "data/raw/Images"]


def available_library(inventory):
    """Tam ve örnek kütüphaneleri karıştırmadan envanter kimliklerini korur."""
    for root in full_dataset_roots():
        if root.is_dir() and all((root / r.category / r.path.name).is_file() for r in inventory):
            return [replace(r, path=root / r.category / r.path.name) for r in inventory]
    if os.environ.get("UCMERCED_IMAGES"):
        raise ValueError("The selected folder does not contain all 2,100 UC Merced TIFFs. See data/README.md.")
    sample = ROOT / "data/sample/Images"
    lookup = {(r.category, r.path.name): r for r in inventory}
    images = [replace(lookup[(p.parent.name, p.name)], path=p) for p in sorted(sample.glob("*/*.tif"))
              if (p.parent.name, p.name) in lookup and p.is_file()]
    if len(images) != 42 or any(sum(i.category == name for i in images) != 2
                                for name in {r.category for r in inventory}):
        raise ValueError("The demonstration library is incomplete. Restore data/sample/Images or select the full dataset.")
    return images


class ProjectData:
    """Başlangıçta piksel verileri yerine envanter ve özet tabloları yükler."""

    def __init__(self):
        self.inventory = list(load_inventory())
        self.images = available_library(self.inventory)
        self.is_sample = len(self.images) != len(self.inventory)
        self.classes = sorted({item.category for item in self.images})
        self.by_name = {item.path.name: item for item in self.images}
        self.evaluation_count = sum(i.partition == "evaluation" for i in self.inventory)
        self.series = {}
        for row in read_rows(EVALUATION / "evaluation_noise_level_summary.csv"):
            if row["selection_criterion"] in ("balanced", "noisy"):
                group = self.series.setdefault(row["noise_type"], {})
                level = group.setdefault(float(row["noise_level"]), {})
                level[row["filter_name"]] = row

        self.best = {}
        self.methods = set()
        for row in read_rows(EVALUATION / "evaluation_filter_summary.csv"):
            if row["selection_criterion"] != "balanced":
                continue
            self.methods.add(row["filter_name"])
            noise = row["noise_type"]
            if noise not in self.best or float(row["mean_psnr_db"]) > float(self.best[noise]["mean_psnr_db"]):
                self.best[noise] = row

    def scope(self, state):
        total = state.number(len(self.inventory))
        text = state.t(("Full study", "Tam çalışma")) + " · " + total
        if self.is_sample:
            text += "     /     " + state.t(("Sample library", "Örnek arşiv")) + " · " + state.number(len(self.images))
        return text


def load_rgb(path: Path) -> QImage:
    try:
        rgb = read_image(path)
    except ValueError:
        return QImage()
    return rgb_image(rgb)


def rgb_image(rgb) -> QImage:
    height, width = rgb.shape[:2]
    # NumPy dizisinin ömründen bağımsız bir RGB kopyası oluştur.
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()


@lru_cache(maxsize=96)
def thumbnail(path: Path) -> QImage:
    image = load_rgb(path)
    if image.isNull():
        return image
    return image.scaled(200, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
