"""Grafik ve tablo çıktılarının geçici bir proje dizininde üretildiğini doğrular."""

import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from run_dataset_analysis import run
from src.visualization import normalized_histogram


def test_histogram_is_normalized_per_channel():
    counts = np.zeros((3, 256), dtype=np.int64)
    counts[:, 0] = [1, 2, 3]
    counts[:, 255] = [3, 2, 1]
    result = normalized_histogram(counts)
    np.testing.assert_allclose(result.sum(axis=1), 1)
    np.testing.assert_allclose(result[:, 255], [0.75, 0.5, 0.25])


def test_tables_and_figures_in_temporary_project(tmp_path):
    # Deneme matrisleri ve tüm çıktılar yalnızca pytest'in geçici alanında bulunur.
    folder = tmp_path / "data/raw/Images/forest"
    folder.mkdir(parents=True)
    (tmp_path / "config").mkdir()
    config = {"dataset_path": "data/raw", "results_path": "results",
              "random_seed": 42, "image_mode": "RGB"}
    (tmp_path / "config/experiment_config.json").write_text(json.dumps(config), encoding="utf-8")
    for index in range(6):
        matrix = np.full((7, 10, 3), 30 * index, dtype=np.uint8)
        cv2.imencode(".png", matrix)[1].tofile(folder / f"test{index}.png")
    (folder / "corrupt.tif").write_bytes(b"bad")
    run(tmp_path)

    metrics = tmp_path / "results/metrics"
    inventory = pd.read_csv(metrics / "dataset_inventory.csv")
    stats = pd.read_csv(metrics / "image_statistics.csv")
    classes = pd.read_csv(metrics / "class_statistics.csv")
    pilot = pd.read_csv(tmp_path / "data/samples/pilot_samples.csv")
    summary = json.loads((metrics / "dataset_summary.json").read_text(encoding="utf-8"))
    assert len(inventory) == 7 and len(stats) == 6 and len(classes) == 1
    assert summary["readable_images"] == 6 and summary["pilot"]["total"] == 5
    assert set(stats.image_id) == set(inventory.loc[inventory.is_readable, "image_id"])
    assert list(pilot) == ["image_id", "class_name", "filename", "relative_path"]
    assert set(pilot.image_id) == set(inventory.loc[inventory.is_pilot, "image_id"])
    assert len(pilot) == 5 and all((tmp_path / p).is_file() for p in pilot.relative_path)
    figures = tmp_path / "results/figures/dataset"
    names = {
        "01_class_distribution.png", "02_class_samples.png", "03_image_dimensions.png",
        "04_rgb_histogram.png", "05_mean_intensity_by_class.png", "06_contrast_by_class.png",
        "07_entropy_by_class.png", "08_edge_density_by_class.png",
    }
    assert {p.name for p in figures.glob("*.png")} == names
    for name in names:
        with Image.open(figures / name) as image:
            assert image.format == "PNG" and min(image.size) > 500
            np.testing.assert_allclose(image.info["dpi"], (300, 300), atol=0.01)
            image.verify()
    assert not plt.get_fignums()
