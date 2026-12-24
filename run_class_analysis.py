"""Aşama 8 sınıf özetinden Balanced filtrelerin ortalama kalite değişimlerini çizer."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image

from src.filters import FILTER_NAMES
from src.visualization import INK, METHOD_COLORS, class_label, save_figure


RESULTS = Path(__file__).resolve().parent / "results"
SOURCE = RESULTS / "evaluation/independent_evaluation_v1/metrics/evaluation_class_summary.csv"
OUTPUT = RESULTS / "figures/class_analysis"
CONDITIONS = [("gaussian", 20, "Gaussian Noise (σ = 20)"),
              ("salt_pepper", 0.05, "Salt-and-Pepper Noise (5%)")]
METRICS = [("mean_delta_psnr_db", "PSNR", "Mean ΔPSNR (dB)", 3),
           ("mean_delta_ssim", "SSIM", "Mean ΔSSIM", 4)]


def draw_heatmap(matrix, title, label, digits, limit, path):
    fig, ax = plt.subplots(figsize=(10, 11.8))
    fig.subplots_adjust(top=0.88, bottom=0.065, left=0.25, right=0.94)
    fig.suptitle(title, fontsize=17, weight="bold", color=INK, y=0.99)
    fig.text(0.5, 0.944, "Independent evaluation   •   1,994 images   •   Balanced settings",
             ha="center", fontsize=11, color="#40586B")
    colors = LinearSegmentedColormap.from_list("change", ["#AD3546", "#FCFCFA", "#006F72"], N=257)
    heatmap = ax.imshow(matrix, cmap=colors, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(3), [name.title() for name in matrix.columns], weight="bold", fontsize=12)
    ax.xaxis.tick_top()
    for tick, name in zip(ax.get_xticklabels(), matrix.columns):
        tick.set_color(METHOD_COLORS[name])
    ax.set_yticks(range(21), [class_label(c) for c in matrix.index], fontsize=11, color=INK)
    ax.tick_params(length=0, pad=10)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{value:+.{digits}f}", ha="center", va="center", fontsize=11,
                color="white" if abs(value) >= 0.61 * limit else INK)
    fig.colorbar(heatmap, ax=ax, fraction=0.05, pad=0.045, aspect=30, label=label)
    fig.text(0.5, 0.018, "Mean change from the noisy input   •   94 airplane images, 95 per other class",
             ha="center", fontsize=10.5, color=INK)
    save_figure(fig, path)
    with Image.open(path) as png:
        if png.format != "PNG" or any(abs(v - 300) > 0.01 for v in png.info["dpi"]):
            raise ValueError(f"PNG biçimi veya çözünürlük hatası: {path}")
        png.verify()
    print(f"{path.name} | 21 × 3 | 300 DPI | {matrix.min().min():+.5f} to {matrix.max().max():+.5f}")


def main():
    data = pd.read_csv(SOURCE)
    data = data[data.selection_criterion == "balanced"]
    for j, (field, metric, label, digits) in enumerate(METRICS, 1):
        matrices = []
        for kind, level, _ in CONDITIONS:
            rows = data[(data.noise_type == kind) & (data.noise_level == level)]
            matrix = rows.pivot(index="class_name", columns="filter_name", values=field)
            if (matrix.shape != (21, 3) or not np.isfinite(matrix.to_numpy()).all()
                    or not rows.sample_count.eq(np.where(rows.class_name == "airplane", 94, 95)).all()):
                raise ValueError(f"Eksik veya hatalı sınıf özeti: {kind}, {level}")
            matrices.append(matrix[list(FILTER_NAMES)].sort_index())
        # Aynı metrikte iki gürültü koşulu da aynı sıfır merkezli ölçeği kullanır.
        limit = max(np.abs(m.to_numpy()).max() for m in matrices)
        for i, ((kind, _, title), matrix) in enumerate(zip(CONDITIONS, matrices)):
            path = OUTPUT / f"{2*i+j:02d}_{kind}_{metric.lower()}_improvement.png"
            draw_heatmap(matrix, f"{title}    ·    {metric} Improvement by Class",
                         label, digits, limit, path)


if __name__ == "__main__":
    main()
