"""Veri setinin örneklerini ve dağılımlarını rapora uygun PNG dosyalarına kaydeder."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .dataset import read_image, select_samples


INK = "#183349"
TEAL = "#14797D"
ORANGE = "#C85817"
NAMES = {
    "baseballdiamond": "Baseball diamond", "denseresidential": "Dense residential",
    "golfcourse": "Golf course", "mediumresidential": "Medium residential",
    "mobilehomepark": "Mobile home park", "parkinglot": "Parking lot",
    "sparseresidential": "Sparse residential", "storagetanks": "Storage tanks",
    "tenniscourt": "Tennis court",
}
BOXPLOTS = [
    ("05_mean_intensity_by_class.png", "mean_intensity", "Mean intensity", "Mean gray level"),
    ("06_contrast_by_class.png", "std_intensity", "Contrast", "Standard deviation of gray levels"),
    ("07_entropy_by_class.png", "shannon_entropy", "Shannon entropy", "Entropy (bits)"),
    ("08_edge_density_by_class.png", "edge_density", "Edge density", "Share of edge pixels"),
]


def class_label(name: str) -> str:
    return NAMES.get(name, name.capitalize())


def save_figure(fig, path: Path) -> None:
    """Beyaz arka plan ve 300 DPI kullanır, kayıttan sonra belleği serbest bırakır."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    finally:
        plt.close(fig)


def chart(title: str, xlabel: str, height: float = 8):
    fig, ax = plt.subplots(figsize=(10, height), layout="constrained")
    ax.set_title(title, loc="left", fontsize=17, color=INK, weight="bold", pad=16)
    ax.set_xlabel(xlabel, labelpad=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ADC0C7")
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DEE6EB", linewidth=0.8)
    return fig, ax


def plot_counts(counts: pd.Series, title: str, path: Path, dimensions=False) -> None:
    # Baskın boyutu ayrı özetle ki az görülen boyutların sayıları da okunabilsin.
    if dimensions and len(counts) > 1 and counts.iloc[0] > counts.sum() / 2:
        common = counts.iloc[0]
        total = counts.sum()
        title = f"{common:,} of {total:,} images measure {counts.index[0]} pixels ({common/total:.2%})"
        counts = counts.iloc[1:]
        xlabel = f"Number of images at each other size ({counts.sum():,} images in total)"
    else:
        xlabel = "Number of images"
    labels = list(counts.index) if dimensions else [class_label(c) for c in counts.index]
    fig, ax = chart(title, xlabel, max(3.5, 1.4 + 0.33 * len(counts)))
    bars = ax.barh(labels, counts.values, height=0.62, color=TEAL)
    ax.invert_yaxis()
    ax.bar_label(bars, padding=6, color=INK, fontsize=10)
    ax.set_xlim(0, counts.max() * 1.12)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
    ax.set_ylabel("Width × height (pixels)" if dimensions else "Land-use class", labelpad=12)
    save_figure(fig, path)


def plot_samples(samples: pd.DataFrame, root: Path, path: Path) -> None:
    fig, axes = plt.subplots(3, 7, figsize=(17.5, 8.4), layout="constrained")
    fig.suptitle("Aerial images by land-use class", fontsize=19, color=INK, weight="bold")
    try:
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, row in zip(axes.flat, samples.itertuples()):
            ax.imshow(read_image(root / row.relative_path), aspect="equal")
            ax.set_title(class_label(row.class_name), color=INK, fontsize=12, pad=5)
        save_figure(fig, path)
    finally:
        plt.close(fig)


def normalized_histogram(counts: np.ndarray) -> np.ndarray:
    """Her kanalın toplam olasılığını ayrı ayrı bire eşitler."""
    return counts / counts.sum(axis=1, keepdims=True)


def plot_histogram(counts: np.ndarray, path: Path) -> None:
    fig, ax = chart("RGB intensity distribution across all readable images", "Intensity", 5.3)
    for values, label, color in zip(
        normalized_histogram(counts), ("Red", "Green", "Blue"),
        ("#C5313C", "#148147", "#245FBE"),
    ):
        ax.plot(np.arange(256), values, color=color, linewidth=1.65, label=label)
    ax.set_xlim(0, 255)
    ax.set_xticks([0, 32, 64, 96, 128, 160, 192, 224, 255])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Share of channel pixels", labelpad=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.legend(frameon=False)
    save_figure(fig, path)


def plot_distribution(stats: pd.DataFrame, field: str, title: str, xlabel: str, path: Path):
    groups = stats.groupby("class_name", sort=True)[field]
    fig, ax = chart(f"{title} by land-use class", xlabel)
    ax.boxplot(
        [values.to_numpy() for _, values in groups],
        tick_labels=[class_label(name) for name, _ in groups],
        orientation="horizontal", widths=0.58, patch_artist=True, showmeans=True,
        boxprops={"facecolor": "#A9DDDB", "edgecolor": TEAL},
        whiskerprops={"color": TEAL}, capprops={"color": TEAL},
        medianprops={"color": INK, "linewidth": 1.8},
        meanprops={"marker": "D", "markersize": 4, "markerfacecolor": ORANGE,
                   "markeredgecolor": ORANGE},
        flierprops={"marker": "o", "markersize": 3, "markeredgecolor": TEAL,
                    "markerfacecolor": "white"},
    )
    ax.invert_yaxis()
    if field == "edge_density":
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Land-use class", labelpad=12)
    ax.set_title("Orange diamonds show means", loc="right", fontsize=10, color=INK, pad=16)
    save_figure(fig, path)


def create_figures(inventory: pd.DataFrame, stats: pd.DataFrame, counts: np.ndarray,
                   root: Path, output: Path, seed: int) -> None:
    """Sınıf grafikleri için aynı sıralamayı ve renkleri kullanır."""
    classes = inventory.class_name.value_counts().sort_index()
    dimensions = inventory.groupby(["width", "height"]).size().sort_values(ascending=False)
    dimensions.index = [f"{w} × {h}" for w, h in dimensions.index]
    samples = select_samples(inventory, per_class=1, seed=seed)
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white"}):
        plot_counts(classes, "Images per land-use class", output / "01_class_distribution.png")
        plot_samples(samples, root, output / "02_class_samples.png")
        plot_counts(dimensions, "Image dimensions", output / "03_image_dimensions.png", True)
        plot_histogram(counts, output / "04_rgb_histogram.png")
        for filename, field, title, xlabel in BOXPLOTS:
            plot_distribution(stats, field, title, xlabel, output / filename)


NOISE_FIGURES = (
    "01_gaussian_noise_levels.png", "02_salt_pepper_noise_levels.png",
    "03_noise_type_comparison.png", "04_gaussian_noise_histograms.png",
    "05_gaussian_sigma_validation.png", "06_salt_pepper_density_validation.png",
    "07_noise_difference_maps.png", "08_noise_zoom_comparison.png",
)


def figure_inputs(examples, pilot, levels):
    """Her grafiğin kaynağını, kullanılan koşulları ve kırpma konumunu kaydeder."""
    plane = [examples["airplane"]["image_id"]]
    harbor = [examples["harbor"]["image_id"]]
    comparison = [row["image_id"] for row in examples.values()]
    all_ids = sorted(pilot.image_id)
    groups = [plane, plane, comparison, all_ids, all_ids, all_ids, plane, harbor]
    return {
        "examples": examples,
        "image_ids_by_figure": dict(zip(NOISE_FIGURES, groups)),
        "sigma": levels["gaussian"][2], "density": levels["salt_pepper"][2],
        "zoom": {"x": 22, "y": 90, "size": 64},
    }


def _show_image(ax, image, title=""):
    ax.imshow(image, interpolation="nearest", aspect="equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=7, color=INK)


def _image_grid(rows, columns, size, title):
    fig, axes = plt.subplots(rows, columns, figsize=size, layout="constrained")
    fig.suptitle(title, color=INK, fontsize=18, weight="bold")
    return fig, axes


def _level_grid(images, kind, levels, path):
    name = "Gaussian noise" if kind == "gaussian" else "Salt-and-pepper noise"
    fig, axes = _image_grid(2, 3, (11, 8.1), f"{name} on the same airplane image")
    _show_image(axes.flat[0], images["original"], "Original")
    for ax, value in zip(axes.flat[1:], levels):
        label = f"σ = {value:g}" if kind == "gaussian" else f"Density = {value:.0%}"
        _show_image(ax, images[kind, value], label)
    save_figure(fig, path)


def _compare_classes(images, info, path):
    sigma, density = info["sigma"], info["density"]
    fig, axes = _image_grid(5, 3, (9, 14.2), "Noise across five land-use classes")
    names = ["Original", f"Gaussian (σ = {sigma:g})", f"Salt-and-pepper ({density:.0%})"]
    for row, name in enumerate(info["examples"]):
        sample = images[name]
        for col, key in enumerate(["original", ("gaussian", sigma), ("salt_pepper", density)]):
            ax = axes[row, col]
            _show_image(ax, sample[key], names[col] if row == 0 else "")
        axes[row, 0].text(-0.055, 0.5, class_label(name), rotation=90, va="center",
                          ha="center", transform=axes[row, 0].transAxes, fontsize=12, weight="bold")
    save_figure(fig, path)


def _raw_histograms(histograms, mean, path):
    from scipy.stats import norm

    fig, axes = _image_grid(2, 3, (13, 7.8), "Raw Gaussian noise across all pilot images")
    for ax, (sigma, (edges, counts)) in zip(axes.flat, histograms.items()):
        density = counts / (counts.sum() * np.diff(edges))
        ax.stairs(density, edges, fill=True, color=TEAL, alpha=0.68, label="Observed density")
        x = np.linspace(mean - 4*sigma, mean + 4*sigma, 501)
        ax.plot(x, norm.pdf(x, loc=mean, scale=sigma), color=ORANGE, linewidth=2,
                label="Normal probability density")
        ax.set(xlim=(x[0], x[-1]), ylim=(0, None), xlabel="Noise (intensity units)",
               ylabel="Probability density")
        ax.set_title(f"σ = {sigma:g}", fontsize=13, weight="bold", color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    last = axes.flat[-1]
    last.set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    last.legend(handles, labels, frameon=False, loc="center left", fontsize=12)
    last.text(0, 0.77, f"{counts.sum():,} channel values per level", transform=last.transAxes,
              fontsize=12, weight="bold")
    last.text(0, 0.22, "Before clipping and rounding\nEach panel spans ±4σ.",
              transform=last.transAxes, fontsize=11, linespacing=1.6)
    save_figure(fig, path)


def _validation_plot(records, gaussian, path):
    """Ek tablo ile birbirine çok yakın ölçümleri de okunabilir kılar."""
    if gaussian:
        title = "Gaussian noise before and after clipping"
        fields = ["target_sigma", "raw_std", "difference_std"]
        labels = ["Target σ", "Raw σ", "Final difference σ"]
        ylabel = "Standard deviation (intensity units)"
    else:
        title = "Salt-and-pepper noise selection and visible changes"
        fields = ["target_density", "selection_ratio", "changed_ratio"]
        labels = ["Target density", "Selected pixels", "Changed pixels"]
        ylabel = "Share of pixels"
    fig, (ax, table_ax) = plt.subplots(2, 1, figsize=(10, 6.6), height_ratios=[3.5, 1.15],
                                      layout="constrained")
    fig.suptitle(title, fontsize=17, color=INK, weight="bold")
    targets = [item[fields[0]] for item in records]
    data = []
    for i, field in enumerate(fields):
        y = [item[field] for item in records]
        ax.plot(targets, y, color=[INK, TEAL, ORANGE][i], linewidth=[1.9, 1.6, 1.4][i],
                marker=["s", "o", "D"][i], markersize=[13, 9, 4][i],
                markerfacecolor=ORANGE if i == 2 else "white",
                linestyle=["--", "-", ":"][i], label=labels[i])
        values = [f"{v:.5f}" if gaussian else f"{v:.6%}" for v in y]
        data.append([labels[i], *values])
    ax.set_xticks(targets, [f"σ = {v:g}" if gaussian else f"{v:.0%}" for v in targets])
    ax.set_xlabel("Target standard deviation" if gaussian else "Target density")
    ax.set_ylabel(ylabel)
    if not gaussian:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DEE6EB")
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(targets)*1.12)
    ax.set_xlim(0, max(targets) * 1.05)
    ax.legend(frameon=False, loc="upper left")
    table_ax.set_axis_off()
    table = table_ax.table(cellText=data, cellLoc="center", bbox=[0, 0, 1, 0.94],
                           colWidths=[0.225] + [0.155]*len(targets))
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#EAF3F4" if col else INK)
        cell.set_text_props(color=INK if col else "white", weight="normal" if col else "bold")
    save_figure(fig, path)


def _difference_maps(images, info, path):
    from matplotlib.colors import PowerNorm

    sigma, density = info["sigma"], info["density"]
    # Küçük farkların da görünmesi için iki haritada tek bir karekök ölçeği kullanılır.
    scale = PowerNorm(gamma=0.5, vmin=0, vmax=255)
    original = images["original"]
    fig, axes = _image_grid(2, 3, (11.8, 8.3), "Pixel changes on the airplane image")
    _show_image(axes[0, 0], original, "Original")
    axes[1, 0].set_axis_off()
    axes[1, 0].text(0.04, 0.68, "Absolute change", weight="bold", fontsize=15,
                    transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.04, 0.58, "Mean absolute difference\nacross the three RGB channels.\n"
                    "Both maps use the same\nsquare-root color scale.", va="top", linespacing=1.6,
                    transform=axes[1, 0].transAxes)
    for col, (kind, level, label) in enumerate([
        ("gaussian", sigma, f"Gaussian (σ = {sigma:g})"),
        ("salt_pepper", density, f"Salt-and-pepper ({density:.0%})"),
    ], 1):
        noisy = images[kind, level]
        _show_image(axes[0, col], noisy, label)
        difference = np.abs(noisy.astype(np.int16) - original.astype(np.int16)).mean(axis=2)
        ax = axes[1, col]
        im = ax.imshow(difference, cmap="inferno", norm=scale, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title("Gaussian difference" if col == 1 else "Salt-and-pepper difference")
    fig.colorbar(im, ax=axes[1, 1:], orientation="horizontal", shrink=0.94, aspect=40,
                 ticks=[0, 5, 20, 50, 100, 150, 200, 255], label="Absolute change (intensity units)")
    save_figure(fig, path)


def _zoom(images, info, path):
    sigma, density = info["sigma"], info["density"]
    crop = info["zoom"]
    x, y, size = crop["x"], crop["y"], crop["size"]
    fig, axes = _image_grid(1, 3, (12, 4.8), f"Harbor detail ({size} × {size} pixels)")
    keys = ["original", ("gaussian", sigma), ("salt_pepper", density)]
    labels = ["Original", f"Gaussian (σ = {sigma:g})", f"Salt-and-pepper ({density:.0%})"]
    for ax, key, label in zip(axes, keys, labels):
        _show_image(ax, images[key][y:y+size, x:x+size], label)
    save_figure(fig, path)


def create_noise_figures(images, histograms, summary, output):
    """Örnekleri doğrudan deneyden alır, görselleştirme için tekrar gürültü üretmez."""
    info = summary["figures"]
    paths = [output / name for name in NOISE_FIGURES]
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white"}):
        for i, kind in enumerate(("gaussian", "salt_pepper")):
            _level_grid(images["airplane"], kind, summary["levels"][kind], paths[i])
        _compare_classes(images, info, paths[2])
        _raw_histograms(histograms, summary["gaussian"][0]["target_mean"], paths[3])
        _validation_plot(summary["gaussian"], True, paths[4])
        _validation_plot(summary["salt_pepper"], False, paths[5])
        _difference_maps(images["airplane"], info, paths[6])
        _zoom(images["harbor"], info, paths[7])


def filter_figure_plan(info, levels):
    """Aşama 3 örneklerini ve tam görüntü üzerindeki kesitleri kayda geçirir."""
    plan = {}
    classes = ["airplane", "forest", "beach", "harbor", "chaparral"]
    center = {"gaussian": info["sigma"], "salt_pepper": info["density"]}

    def entry(name, kind, level, label=""):
        return {
            **info["examples"][name], "class_name": name,
            "noise_type": kind, "noise_level": level, "label": label,
        }

    def add(filename, title, rows, crop=None, residuals=False):
        plan[filename] = {
            "title": title, "rows": rows, "crop": crop, "residuals": residuals,
        }

    for i, kind in enumerate(("gaussian", "salt_pepper")):
        gaussian = kind == "gaussian"
        noise = "Gaussian noise" if gaussian else "Salt-and-pepper noise"
        level = center[kind]
        setting = f"σ = {level:g}" if gaussian else f"density = {level:.0%}"
        condition = f"{noise} ({setting})"
        level_file = "01_gaussian_noise" if gaussian else "02_salt_pepper"
        add(
            f"{level_file}_filter_comparison.png",
            f"{noise} on an airplane image at five levels",
            [entry("airplane", kind, v, f"σ = {v:g}" if gaussian else f"{v:.0%} density")
             for v in levels[kind]],
        )
        add(f"0{i+3}_{kind}_class_comparison.png", f"{condition} across five land-use classes",
            [entry(name, kind, level, class_label(name)) for name in classes])
        add(f"0{i+5}_{kind}_zoom_comparison.png", f"Harbor detail with {condition}",
            [entry("harbor", kind, level)], crop=info["zoom"])
        add(f"0{i+7}_{kind}_residual_maps.png", f"Airplane residuals with {condition}",
            [entry("airplane", kind, level)], residuals=True)

    # Limandaki iskele kenarı ve ormandaki ağaç dokusu özgün görüntülerden seçildi.
    for number, name, title, x, y in [
        ("09_edge", "harbor", "Pier edges and boats", 151, 13),
        ("10_texture", "forest", "Fine canopy texture", 90, 42),
    ]:
        add(f"{number}_detail_comparison.png", f"{title} under two noise conditions",
            [entry(name, "gaussian", center["gaussian"], f"Gaussian noise\nσ = {info['sigma']:g}"),
             entry(name, "salt_pepper", center["salt_pepper"],
                   f"Salt-and-pepper\n{info['density']:.0%} density")],
            crop={"x": x, "y": y, "size": 80})
    return dict(sorted(plan.items()))


def filter_example_keys(plan):
    return {
        (row["image_id"], row["noise_type"], row["noise_level"])
        for figure in plan.values() for row in figure["rows"]
    }


def _filter_caption(params):
    g, m, b = params["gaussian"], params["median"], params["bilateral"]
    return (
        f"Gaussian filter   {g['kernel_size']} × {g['kernel_size']}, "
        f"σx = {g['sigma_x']:g}, σy = {g['sigma_y']:g}      •      "
        f"Median filter   {m['kernel_size']} × {m['kernel_size']}      •      "
        f"Bilateral filter   d = {b['diameter']}, σcolor = {b['sigma_color']:g}, "
        f"σspace = {b['sigma_space']:g}"
    )


def _filter_residuals(fig, axes, frames):
    """Bütün farklar için aynı 0–255 aralığını ve aynı renk dönüşümünü kullanır."""
    from matplotlib.colors import PowerNorm

    scale = PowerNorm(gamma=0.5, vmin=0, vmax=255)
    reference = frames[0].astype(np.int16)
    axes[0].set_axis_off()
    axes[0].text(0.05, 0.72, "Original reference", weight="bold", fontsize=14, color=INK)
    axes[0].text(0.05, 0.60, "Each map shows the\nmean absolute change\nacross RGB channels.\n\n"
                 "Shared square-root\ncolor scale.", va="top", linespacing=1.4, fontsize=11)
    for ax, image in zip(axes[1:], frames[1:]):
        difference = np.abs(reference - image.astype(np.int16)).mean(axis=2)
        plotted = ax.imshow(difference, norm=scale, cmap="inferno", interpolation="nearest")
        ax.set_axis_off()
    left = axes[1].get_position().x0
    right = axes[-1].get_position().x1
    height = fig.get_figheight()
    bar = fig.add_axes([left, 0.97 / height, right - left, 0.14 / height])
    fig.colorbar(plotted, cax=bar, orientation="horizontal", ticks=[0, 5, 20, 50, 100, 150, 200, 255],
                 label="Mean absolute RGB difference from the original (intensity units)")


def _filter_grid(spec, images, params, path):
    titles = ["Original", "Noisy", "Gaussian Filter", "Median Filter", "Bilateral Filter"]
    rows, crop = spec["rows"], spec["crop"]
    count = len(rows) + int(spec["residuals"])
    # Sabit fiziksel aralıklar, tek satır ve beş satırda aynı panel boyutunu sağlar.
    tile, gap = 2.55, 0.08
    left = 0.72 if len(rows) > 1 else 0.08
    top = 1.03
    bottom = 1.36 if spec["residuals"] else 0.50
    width = left + 5 * tile + 4 * gap + 0.08
    height = top + count * tile + (count - 1) * gap + bottom
    fig, axes = plt.subplots(count, 5, squeeze=False, figsize=(width, height))
    fig.subplots_adjust(left=left/width, right=1-0.08/width, bottom=bottom/height,
                        top=1-top/height, wspace=gap/tile, hspace=gap/tile)
    heading = spec["title"]
    if crop:
        heading += f"  ·  {crop['size']} × {crop['size']} pixels"
    fig.suptitle(heading, y=1-0.10/height, fontsize=18, color=INK, weight="bold")
    fig.text(0.5, 0.16/height, _filter_caption(params), ha="center", fontsize=11, color=INK)
    for i, row in enumerate(rows):
        frames = images[row["image_id"], row["noise_type"], row["noise_level"]]
        for j, frame in enumerate(frames):
            if crop:
                x, y, size = crop["x"], crop["y"], crop["size"]
                frame = frame[y:y+size, x:x+size]
                if frame.shape[:2] != (size, size):
                    raise ValueError("Görsel kesiti görüntü sınırları dışında.")
            _show_image(axes[i, j], frame, titles[j] if i == 0 else "")
        if row["label"]:
            axes[i, 0].text(-0.13, 0.5, row["label"], transform=axes[i, 0].transAxes,
                            ha="center", va="center", rotation=90, fontsize=12,
                            weight="bold", color=TEAL)
    if spec["residuals"]:
        _filter_residuals(fig, axes[1], frames)
    save_figure(fig, path)


def create_filter_figures(images, plan, params, output):
    """Yalnızca pilot döngüsünde ayrılmış sonuçları çizer, filtreleri yeniden çağırmaz."""
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white"}):
        for filename, spec in plan.items():
            print(f"Saving {filename}", flush=True)
            _filter_grid(spec, images, params, output / filename)


METHOD_COLORS = {"noisy": "#637589", "gaussian": TEAL, "median": ORANGE, "bilateral": "#73539F"}
FILTER_MARKERS = {"gaussian": "o", "median": "s", "bilateral": "D"}
METRIC_FIGURES = (
    ("01_psnr_validation.png", "psnr_db", "PSNR relative to the original", "PSNR (dB)"),
    ("02_ssim_validation.png", "ssim", "RGB similarity to the original", "SSIM"),
    ("03_psnr_improvement.png", "delta_psnr_db", "Change in PSNR after filtering", "ΔPSNR (dB)"),
    ("04_ssim_improvement.png", "delta_ssim", "Change in RGB similarity after filtering", "ΔSSIM"),
)


def _noise_caption(kind, level):
    if kind == "gaussian":
        return f"Gaussian noise (σ = {level:g})"
    return f"Salt-and-pepper noise ({level:.0%} density)"


def _metric_panels(title, levels, note, height, legend=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, height), sharey=True)
    top = 1.84 if legend else 1.45
    fig.subplots_adjust(top=1-top/height, bottom=0.72/height, left=0.105, right=0.98, wspace=0.09)
    fig.suptitle(title, y=1-0.07/height, fontsize=19, weight="bold", color=INK)
    fig.text(0.5, 1-0.53/height, f"Five-image validation only    •    {note}",
             ha="center", fontsize=11, color="#41586C")
    for ax, (kind, level) in zip(axes, levels.items()):
        ax.set_title(_noise_caption(kind, level), fontsize=13, weight="bold", pad=10, color=INK)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#ADC0C7")
        ax.tick_params(axis="both", length=0, pad=7)
    return fig, axes


def _method_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, 1-0.95/fig.get_figheight()),
               ncol=len(labels), frameon=False, columnspacing=2.2, handlelength=1.4, fontsize=11)


def _quality_bars(quality, levels, field, title, label, path):
    """İki panel aynı ekseni kullanır. Negatif çubuklar sıfırın solunda kalır."""
    delta = field.startswith("delta")
    methods = list(FILTER_MARKERS if delta else METHOD_COLORS)
    data = quality[quality.method.isin(methods)]
    filenames = quality.filename.unique()
    note = "Filtered score minus noisy score" if delta else "Each score uses all three RGB channels"
    fig, axes = _metric_panels(title, levels, note, 9.2 if delta else 10.4)
    low, high = min(0.0, data[field].min()), max(0.0, data[field].max())
    span = high - low or 1
    digits = 3 if "ssim" in field else 2
    if delta:
        digits += 1
    for ax, kind in zip(axes, levels):
        panel = data[data.noise_type == kind].pivot(index="filename", columns="method", values=field)
        centers = np.arange(len(filenames)) * (len(methods) + 1)
        for i, name in enumerate(methods):
            y = centers + i - (len(methods) - 1) / 2
            values = panel.loc[filenames, name]
            bars = ax.barh(y, values, height=0.78, color=METHOD_COLORS[name], label=name.title())
            labels = [f"{v:+.{digits}f}" if delta else f"{v:.{digits}f}" for v in values]
            annotations = ax.bar_label(bars, labels=labels, padding=4, fontsize=9.5, color=INK)
            # Sıfıra çok yakın düşüşlerde bile yöntem rengi ve işaret görülsün.
            for text, value in zip(annotations, values):
                if value < 0:
                    text.set_color(METHOD_COLORS[name])
                    text.set_weight("bold")
        for center in (centers[1:] + centers[:-1]) / 2:
            ax.axhline(center, color="#E3EBF0", linewidth=0.85)
        if delta:
            ax.axvline(0, linewidth=1.65, color=INK, zorder=0.8)
        ax.set_yticks(centers, [Path(f).stem for f in filenames], fontsize=11)
        ax.set_ylim(centers[-1] + len(methods)/2 + 0.4, -len(methods)/2 - 0.4)
        ax.set_xlim(low - (0.18*span if low < 0 or delta else 0), high + 0.19*span)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xlabel(label, labelpad=9)
        ax.grid(axis="x", color="#DEE6EB", linewidth=0.8)
    _method_legend(fig, axes[0])
    save_figure(fig, path)


def _time_scale(ax, axis, values):
    """Süreler geniş aralığa yayılırsa ölçeği etiketleyerek küçük farkları görünür kılar."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    low, high = values.min(), values.max()
    if low > 0 and high / low > 5:
        limits = low * 0.77, high * 1.31
        ticks = [m * 10.0**power for power in range(-6, 6) for m in (1, 1.5, 2, 3, 5, 7)
                 if limits[0] < m * 10.0**power < limits[1]]
        if axis == "x":
            ax.set_xscale("log")
            ax.set_xticks(ticks)
            ax.set_xlim(limits)
        else:
            ax.set_yscale("log")
            ax.set_yticks(ticks)
            ax.set_ylim(limits)
        target = ax.xaxis if axis == "x" else ax.yaxis
        target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        target.set_minor_formatter(NullFormatter())
        ax.tick_params(axis=axis, which="minor", length=0)
        return "Median processing time (ms, log scale)"
    return "Median processing time (ms)"


def _timing_panels(filtered, levels, repetitions, path):
    note = f"Each point is one image’s median of {repetitions} runs. Labels show group medians."
    fig, axes = _metric_panels("Filter time per image", levels, note, 6.4, legend=False)
    for ax, kind in zip(axes, levels):
        panel = filtered[filtered.noise_type == kind]
        for i, (method, marker) in enumerate(FILTER_MARKERS.items()):
            values = panel.loc[panel.method == method, "time_median_ms"].to_numpy()
            color = METHOD_COLORS[method]
            ax.boxplot(values, positions=[i], widths=0.46, showfliers=False, patch_artist=True,
                       boxprops={"facecolor": color + "25", "edgecolor": color, "linewidth": 1.4},
                       whiskerprops={"color": color}, capprops={"color": color},
                       medianprops={"color": INK, "linewidth": 2})
            ax.scatter(i + np.linspace(-0.16, 0.16, len(values)), values, color=color,
                       s=48, edgecolor="white", linewidth=0.8, marker=marker, zorder=4)
        labels = []
        for method in FILTER_MARKERS:
            median = panel.loc[panel.method == method, "time_median_ms"].median()
            labels.append(f"{method.title()}\n{median:.4f} ms")
        ax.set_xticks(range(len(labels)), labels)
        ax.grid(axis="y", color="#DEE6EB", linewidth=0.8)
        label = _time_scale(ax, "y", filtered.time_median_ms)
    axes[0].set_ylabel(label, labelpad=10)
    save_figure(fig, path)


def _tradeoff(filtered, levels, path):
    fig, axes = _metric_panels("PSNR and processing time", levels,
                               "Each mark represents one image and one filter", 6.9)
    for ax, kind in zip(axes, levels):
        panel = filtered[filtered.noise_type == kind]
        for method, marker in FILTER_MARKERS.items():
            rows = panel[panel.method == method]
            ax.scatter(rows.time_median_ms, rows.psnr_db, s=77, color=METHOD_COLORS[method],
                       marker=marker, label=method.title(), edgecolor="white", linewidth=0.9, alpha=0.9)
        ax.grid(color="#DEE6EB", linewidth=0.8)
        ax.set_xlabel(_time_scale(ax, "x", filtered.time_median_ms), labelpad=10)
        ax.margins(y=0.12)
    axes[0].set_ylabel("PSNR (dB)", labelpad=10)
    _method_legend(fig, axes[0])
    save_figure(fig, path)


def _scored_grid(rows, examples, levels, name, path):
    """Ölçülen dizileri ve aynı koşula ait tablo değerlerini birlikte gösterir."""
    fig, axes = plt.subplots(2, 5, figsize=(14.6, 8.0))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.832, bottom=0.089, wspace=0.057, hspace=0.31)
    fig.suptitle(f"Image quality and filter time on {rows.filename.iloc[0]}", y=0.99,
                 color=INK, weight="bold", fontsize=19)
    fig.text(0.5, 0.929, "Five-image validation only    •    RGB scores use the original as reference"
             "    •    Times show medians", ha="center", fontsize=11, color="#41586C")
    for i, (kind, level) in enumerate(levels.items()):
        records = rows[rows.noise_type == kind].set_index("method")
        for j, method in enumerate(["original", *METHOD_COLORS]):
            ax = axes[i, j]
            _show_image(ax, examples[name, kind][method])
            color = METHOD_COLORS.get(method, INK)
            if i == 0:
                ax.set_title(method.title(), weight="bold", color=color, fontsize=13, pad=8)
            if method == "original":
                ax.text(-0.13, 0.5, _noise_caption(kind, level).replace(" (", "\n("),
                        rotation=90, transform=ax.transAxes, ha="center", va="center",
                        color=INK, fontsize=11, weight="bold")
                continue
            row = records.loc[method]
            ax.text(0.5, -0.052, f"PSNR {row.psnr_db:.2f} dB   ·   SSIM {row.ssim:.4f}",
                    transform=ax.transAxes, fontsize=10, ha="center", va="top")
            if method != "noisy":
                ax.text(0.5, -0.15, f"Processing time {row.time_median_ms:.4f} ms",
                        transform=ax.transAxes, fontsize=10, color=color, ha="center", va="top")
    save_figure(fig, path)


def create_metric_figures(quality, examples, summary, output):
    """Beş görüntüden elde edilen sonuçları yeniden filtreleme yapmadan çizer."""
    levels = summary["noise_conditions"]
    filtered = quality[quality.method != "noisy"]
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white"}):
        for filename, field, title, label in METRIC_FIGURES:
            _quality_bars(quality, levels, field, title, label, output / filename)
        _timing_panels(filtered, levels, summary["benchmark"]["timing_repetitions"],
                       output / "05_processing_time_validation.png")
        _tradeoff(filtered, levels, output / "06_quality_time_tradeoff.png")
        for i, name in enumerate(("airplane", "harbor"), 7):
            rows = quality[quality.class_name == name]
            _scored_grid(rows, examples, levels, name, output / f"{i:02}_{name}_metrics_comparison.png")


PILOT_NOISE = {"gaussian": "Gaussian noise", "salt_pepper": "Salt-and-pepper noise"}
PILOT_LINES = (
    ("01_gaussian_psnr_vs_sigma", "gaussian", "mean_psnr_db", "PSNR (dB)"),
    ("02_gaussian_ssim_vs_sigma", "gaussian", "mean_ssim", "Structural Similarity (SSIM)"),
    ("03_salt_pepper_psnr_vs_density", "salt_pepper", "mean_psnr_db", "PSNR (dB)"),
    ("04_salt_pepper_ssim_vs_density", "salt_pepper", "mean_ssim", "Structural Similarity (SSIM)"),
    ("05_gaussian_psnr_improvement", "gaussian", "mean_delta_psnr_db", "ΔPSNR (dB)"),
    ("06_gaussian_ssim_improvement", "gaussian", "mean_delta_ssim", "ΔSSIM"),
    ("07_salt_pepper_psnr_improvement", "salt_pepper", "mean_delta_psnr_db", "ΔPSNR (dB)"),
    ("08_salt_pepper_ssim_improvement", "salt_pepper", "mean_delta_ssim", "ΔSSIM"),
)


def _pilot_title(fig, title, detail):
    height = fig.get_figheight()
    fig.suptitle(title, y=1-0.07/height, fontsize=18, weight="bold", color=INK)
    fig.text(0.5, 1-0.52/height, f"Pilot experiment   •   105 images   •   {detail}",
             fontsize=11, color="#41586C", ha="center")


def _level_labels(kind, levels):
    if kind == "gaussian":
        return [f"{v:g}" for v in levels]
    return [f"{v:.0%}" for v in levels]


def _pilot_axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ADC0C7")
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE8ED", linewidth=0.9)


def _pilot_curve(levels, kind, field, label, path):
    """Seviye noktalarını gerçek sayısal konumlarına yerleştirir."""
    delta = "delta" in field
    markers = {"noisy": "^", **FILTER_MARKERS}
    methods = list(FILTER_MARKERS if delta else METHOD_COLORS)
    scores = levels[levels.noise_type == kind].pivot(
        index="noise_level", columns="method", values=field).sort_index()
    x = scores.index.to_numpy()
    ticks = _level_labels(kind, x)
    xlabel = "Noise standard deviation (σ)" if kind == "gaussian" else "Noise density (%)"
    fig, (ax, bottom) = plt.subplots(2, 1, figsize=(10.6, 7.6), height_ratios=[3.4, 1.22])
    fig.subplots_adjust(top=0.807, bottom=0.02, left=0.105, right=0.974, hspace=0.41)
    title = f"{PILOT_NOISE[kind]}    ·    Mean {label}"
    if delta:
        title = f"{PILOT_NOISE[kind]}    ·    Mean change in " + (
            "Structural Similarity (SSIM)" if "ssim" in field else "PSNR")
        ax.axhline(0, color=INK, linewidth=1.6, zorder=1)
    _pilot_title(fig, title, "Changes relative to the noisy input" if delta else
                 "Each score uses the original RGB image as reference")
    _pilot_axes(ax)
    data = []
    digits = 4 if "ssim" in field else 3
    for name in methods:
        values = scores[name]
        ax.plot(x, values, marker=markers[name], color=METHOD_COLORS[name],
                linestyle="--" if name == "noisy" else "-", label=name.title(),
                linewidth=2.2, markersize=7, markeredgecolor="white", markeredgewidth=0.7)
        cells = [f"{v:+.{digits}f}" if delta else f"{v:.{digits}f}" for v in values]
        data.append([name.title(), *cells])
    ax.set_xticks(x, ticks)
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_ylabel(f"Mean {label}", labelpad=10)
    ax.margins(x=0.035, y=0.11)
    _method_legend(fig, ax)
    bottom.set_axis_off()
    table = bottom.table(cellText=data, colLabels=["Method", *ticks], cellLoc="center",
                         colWidths=[0.20] + [0.16]*5, bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not r else "#EDF4F6" if r % 2 else "#F6F9FA")
        if not r:
            cell.set_text_props(weight="bold", color="white")
        elif not c:
            cell.set_text_props(weight="bold", color=METHOD_COLORS[methods[r-1]])
    save_figure(fig, path)


def _pilot_time_distribution(filtered, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.65), sharey=True)
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.09, right=0.99, wspace=0.08)
    _pilot_title(fig, "Distribution of processing times by filter",
                 "525 condition medians per filter in each panel   •   All observations retained")
    for ax, (kind, title) in zip(axes, PILOT_NOISE.items()):
        panel = filtered[filtered.noise_type == kind]
        _pilot_axes(ax)
        ax.set_title(title, fontsize=13, weight="bold", pad=12, color=INK)
        ticks = []
        for i, method in enumerate(FILTER_MARKERS):
            color = METHOD_COLORS[method]
            values = panel.loc[panel.method == method, "time_median_ms"].to_numpy()
            # Tekrarlanabilir yatay kaydırma süreleri değiştirmez.
            offset = np.random.default_rng(42).uniform(-0.21, 0.21, len(values))
            ax.scatter(i + offset, values, color=color, s=10, alpha=0.31, linewidths=0)
            ax.boxplot(values, positions=[i], widths=0.51, patch_artist=True, showfliers=False,
                       boxprops={"facecolor": color+"22", "edgecolor": color, "linewidth": 1.6},
                       whiskerprops={"color": color}, capprops={"color": color},
                       medianprops={"color": INK, "linewidth": 2.2})
            ticks.append(f"{method.title()}\n{np.median(values):.5f} ms")
        ax.set_xticks(range(3), ticks)
        label = _time_scale(ax, "y", filtered.time_median_ms)
    axes[0].set_ylabel(label, labelpad=10)
    save_figure(fig, path)


def _pilot_tradeoff(levels, path):
    from matplotlib.lines import Line2D

    data = levels[levels.method != "noisy"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.3), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.76, bottom=0.19, wspace=0.09)
    _pilot_title(fig, "Mean PSNR and median processing time",
                 "Labels give Gaussian σ or salt-and-pepper density")
    handles = [Line2D([], [], marker="o", markersize=9, color=METHOD_COLORS[m], label=m.title(),
                      linestyle="none") for m in FILTER_MARKERS]
    fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.866), frameon=False)
    for ax, (kind, title) in zip(axes, PILOT_NOISE.items()):
        panel = data[data.noise_type == kind]
        _pilot_axes(ax)
        ax.set_title(title, weight="bold", fontsize=13, color=INK, pad=12)
        values = sorted(panel.noise_level.unique())
        labels = _level_labels(kind, values)
        for marker, level, label in zip(["o", "s", "^", "D", "X"], values, labels):
            points = panel[panel.noise_level == level]
            ax.scatter(points.median_time_ms, points.mean_psnr_db, marker=marker,
                       c=[METHOD_COLORS[m] for m in points.method], s=62, linewidth=0.9,
                       edgecolor="white", label="σ "+label if kind == "gaussian" else label)
        # Yakın sonuçlarda yalnızca yazıları ayır, ölçüm noktalarını oynatma.
        for method, group in panel.groupby("method"):
            ordered = group.sort_values("mean_psnr_db")
            y = ordered.mean_psnr_db.to_numpy()
            centers = np.maximum.accumulate(y - 1.45*np.arange(len(y))) + 1.45*np.arange(len(y))
            centers -= (centers - y).mean()
            side = -1 if method == "bilateral" else 1
            for point, center in zip(ordered.itertuples(), centers):
                text = _level_labels(kind, [point.noise_level])[0]
                ax.annotate(("σ " if kind == "gaussian" else "") + text,
                            (point.median_time_ms, point.mean_psnr_db),
                            xytext=(point.median_time_ms * 1.14**side, center),
                            ha="left" if side == 1 else "right", va="center",
                            color=METHOD_COLORS[method], fontsize=9.5,
                            arrowprops={"arrowstyle": "-", "lw": 0.8,
                                        "color": METHOD_COLORS[method], "shrinkB": 4})
        ax.set_xlabel(_time_scale(ax, "x", data.median_time_ms), labelpad=8)
        ax.margins(y=0.10)
        legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5,
                           handletextpad=0.25, columnspacing=1.05, frameon=False)
        for handle in legend.legend_handles:
            handle.set_color(INK)
    axes[0].set_ylabel("Mean PSNR (dB)", labelpad=10)
    save_figure(fig, path)


def _pilot_rates(levels, path):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), sharey=True)
    fig.subplots_adjust(top=0.785, bottom=0.09, left=0.09, right=0.985, wspace=0.10, hspace=0.39)
    _pilot_title(fig, "Share of images improved by filtering",
                 "Each point uses 105 paired comparisons at one level")
    styles = [("psnr_improvement_rate", "PSNR", "o", "-"),
              ("ssim_improvement_rate", "Structural Similarity (SSIM)", "s", "--")]
    handles = [Line2D([], [], color=INK, marker=marker, linestyle=line,
                      markerfacecolor="white" if line == "--" else INK, label=label)
               for _, label, marker, line in styles]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.884), ncol=2, frameon=False)
    for row, (kind, title) in enumerate(PILOT_NOISE.items()):
        for col, name in enumerate(FILTER_MARKERS):
            ax = axes[row, col]
            _pilot_axes(ax)
            group = levels[(levels.noise_type == kind) & (levels.method == name)]
            color = METHOD_COLORS[name]
            x = group.noise_level
            for field, _, marker, line in styles:
                ax.plot(x, group[field], color=color, linestyle=line, marker=marker, linewidth=2,
                        markersize=8 if line == "-" else 5,
                        markerfacecolor="white" if line == "--" else color)
            ax.set_xticks(x, _level_labels(kind, x))
            ax.set_ylim(-0.055, 1.055)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_title(name.title(), weight="bold", color=color, fontsize=13, pad=9)
            ax.set_xlabel("Gaussian σ" if row == 0 else "Salt-and-pepper density")
            if col == 0:
                ax.set_ylabel("Improvement rate", labelpad=9)
    save_figure(fig, path)


def _pilot_disagreement(filtered, path):
    from matplotlib.patches import Patch
    from .analysis import CHANGE_LABELS

    fig, (ax, scores) = plt.subplots(1, 2, figsize=(14.8, 6.3), width_ratios=[1.65, 1])
    fig.subplots_adjust(top=0.735, bottom=0.15, left=0.18, right=0.99, wspace=0.04)
    _pilot_title(fig, "Direction of PSNR and SSIM changes",
                 "525 comparisons per row   •   Each sign is relative to the noisy score")
    colors = [TEAL, "#BD4A52", "#D89437", "#6557A0", "#8898A7"]
    labels = ["Both improved", "Both degraded", "PSNR ↑  SSIM ↓", "PSNR ↓  SSIM ↑", "Zero in either"]
    handles = [Patch(facecolor=c, label=l) for c, l in zip(colors, labels)]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.842),
               ncol=5, frameon=False, columnspacing=1.4, handlelength=1.3)
    names = []
    for kind in PILOT_NOISE:
        for method in FILTER_MARKERS:
            part = filtered[(filtered.noise_type == kind) & (filtered.method == method)]
            fractions = part.change_category.value_counts(normalize=True).reindex(
                CHANGE_LABELS, fill_value=0)
            i = len(names)
            left = 0
            for j, fraction in enumerate(fractions):
                ax.barh(i, fraction, left=left, height=0.61, color=colors[j])
                scores.text(j, i, f"{fraction:.1%}", ha="center", va="center", fontsize=10.5)
                left += fraction
            names.append(("Gaussian" if kind == "gaussian" else "Salt-and-pepper")
                         + "   /   " + method.title())
    ax.set_yticks(range(6), names, fontsize=10.5)
    ax.text(-0.016, -0.83, "Noise   /   Filter", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=11, weight="bold")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of comparisons", labelpad=8)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    scores.set_xlim(-0.5, 4.5)
    scores.set_axis_off()
    for j, symbol in enumerate(["↑ ↑", "↓ ↓", "↑ ↓", "↓ ↑", "Zero"]):
        scores.text(j, -0.83, symbol, ha="center", va="center", color=colors[j],
                    fontsize=12, weight="bold")
    for axis in [ax, scores]:
        axis.set_ylim(5.5, -0.5)
        axis.axhline(2.5, color="#C8D7DE", linewidth=1)
    save_figure(fig, path)


def _pilot_heatmap(matrix, kind, level, limit, path):
    from matplotlib.colors import LinearSegmentedColormap

    fig, ax = plt.subplots(figsize=(9, 10))
    fig.subplots_adjust(top=0.86, bottom=0.045, left=0.29, right=0.91)
    _pilot_title(fig, f"Mean ΔSSIM by class    ·    {_noise_caption(kind, level)}",
                 "Five images per class   •   Shared scale centered on zero")
    colors = LinearSegmentedColormap.from_list("change", ["#AD3546", "#FCFCFA", "#006F72"])
    im = ax.imshow(matrix, aspect="auto", cmap=colors, vmin=-limit, vmax=limit)
    ax.set_xticks(range(3), [m.title() for m in matrix.columns], weight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(matrix)), [class_label(c) for c in matrix.index])
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)
    for label, name in zip(ax.get_xticklabels(), matrix.columns):
        label.set_color(METHOD_COLORS[name])
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{value:+.4f}", ha="center", va="center", fontsize=10,
                color="white" if abs(value) >= 0.61 * limit else INK)
    fig.colorbar(im, ax=ax, fraction=0.055, pad=0.045, aspect=30,
                 label="Change in Structural Similarity (SSIM)")
    save_figure(fig, path)


def _pilot_summary_table(levels, path):
    fig, ax = plt.subplots(figsize=(15.2, 6.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.12)
    _pilot_title(fig, "Baseline quality by noise type and level",
                 "Arithmetic means of 105 scores per cell   •   Best values include the noisy input")
    ax.set_axis_off()
    headers = ["Noise", "Level"] + [name.title() for name in METHOD_COLORS]*2
    data, winners = [], []
    for (kind, level), group in levels.groupby(["noise_type", "noise_level"]):
        tick = _level_labels(kind, [level])[0]
        row = ["Gaussian" if kind == "gaussian" else "Salt-and-pepper",
               f"σ = {tick}" if kind == "gaussian" else tick]
        highlights = []
        for field, digits in [("mean_psnr_db", 3), ("mean_ssim", 4)]:
            values = group.set_index("method").loc[list(METHOD_COLORS), field]
            for value in values:
                if np.isclose(value, values.max(), rtol=0, atol=1e-12):
                    highlights.append(len(row))
                row.append(f"{value:.{digits}f}")
        data.append(row)
        winners.append(highlights)
    table = ax.table(cellText=data, colLabels=headers, bbox=[0, 0, 1, 1], cellLoc="center",
                     colWidths=[0.14, 0.08] + [0.0975]*8)
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor(INK if c < 2 else METHOD_COLORS[headers[c].lower()])
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F1F6F8" if r <= 5 else "#FBF5EE")
            if c in winners[r-1]:
                cell.set_text_props(weight="bold", color=INK)
                cell.set_facecolor("#CBE6E5")
    for x, text in [(0.415, "Mean PSNR (dB)"), (0.805, "Mean Structural Similarity (SSIM)")]:
        ax.text(x, 1.043, text, transform=ax.transAxes, fontsize=13, weight="bold", ha="center")
    ax.axvline(0.61, color="white", linewidth=3)
    ax.axhline(5/11, color="#ACBEC8", linewidth=1.3)
    fig.text(0.5, 0.044, "Shading marks the highest mean for each metric and level. "
             "Comparisons use unrounded values.", ha="center", fontsize=10.5)
    save_figure(fig, path)


def create_pilot_figures(quality, tables, output):
    """Üç pilot tablosunu kullanır. Özgün dosya açmaz veya filtre çağırmaz."""
    from .analysis import classify_improvements

    levels = tables["pilot_noise_level_summary"]
    classes = tables["pilot_class_summary"]
    filtered = classify_improvements(quality)
    names = []

    def target(stem):
        names.append(stem + ".png")
        print(f"Saving {names[-1]}", flush=True)
        return output / names[-1]

    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white"}):
        for stem, kind, field, label in PILOT_LINES:
            _pilot_curve(levels, kind, field, label, target(stem))
        _pilot_time_distribution(filtered, target("09_processing_time_distribution"))
        _pilot_tradeoff(levels, target("10_quality_time_tradeoff"))
        _pilot_rates(levels, target("11_filter_improvement_rates"))
        _pilot_disagreement(filtered, target("12_metric_disagreement"))
        matrices = {}
        for kind, level in [("gaussian", 20), ("salt_pepper", 0.05)]:
            group = classes[(classes.noise_type == kind) & (classes.noise_level == level)]
            matrices[kind, level] = group.pivot(index="class_name", columns="method",
                                               values="mean_delta_ssim")[list(FILTER_MARKERS)]
        limit = max(float(matrix.abs().max().max()) for matrix in matrices.values()) or 1.0
        for index, ((kind, level), matrix) in enumerate(matrices.items(), 13):
            _pilot_heatmap(matrix, kind, level, limit, target(f"{index}_{kind}_class_heatmap"))
        _pilot_summary_table(levels, target("15_baseline_summary"))
    return names


# Bağımsız değerlendirmenin tamamlayıcı sınıf, özellik ve kenar grafikleri.
def _final_title(fig, title, note):
    fig.suptitle(title, y=0.99, fontsize=17, weight="bold", color=INK)
    fig.text(0.5, 0.99-0.47/fig.get_figheight(), note, ha="center", fontsize=11, color="#40586B")


def _final_class_maps(folder, performance):
    """Önceki dört sınıf haritasını korur. Eksik olanı aynı çizim işleviyle üretir."""
    from shutil import copyfile
    from run_class_analysis import CONDITIONS, METRICS, OUTPUT, SOURCE, draw_heatmap

    paths = []
    for i, (kind, level, title) in enumerate(CONDITIONS):
        for j, (field, metric, label, digits) in enumerate(METRICS, 1):
            stem = f"{2*i+j:02d}_{kind}"
            previous = OUTPUT / f"{stem}_{metric.lower()}_improvement.png"
            target = folder / f"{stem}_class_{metric.lower()}_heatmap.png"
            if previous.exists() and previous.stat().st_mtime >= SOURCE.stat().st_mtime:
                copyfile(previous, target)
            else:
                matrices = []
                for noise, value, _ in CONDITIONS:
                    part = performance[(performance.noise_type == noise) & (performance.noise_level == value)]
                    matrix = part.pivot(index="class_name", columns="filter_name", values=field)
                    matrices.append(matrix[list(FILTER_MARKERS)].sort_index())
                limit = max(np.abs(m.to_numpy()).max() for m in matrices)
                draw_heatmap(matrices[i], f"{title}    ·    {metric} Improvement by Class",
                             label, digits, limit, target)
            paths.append(target)
    return paths


def _final_levels(table):
    """On düzeyi aynı sırada gösterir."""
    keys = ["noise_type", "noise_level"]
    order = table[keys].drop_duplicates().sort_values(keys)
    return [f"Gaussian  σ = {v:g}" if k == "gaussian" else f"Salt-and-pepper  {v:.0%}"
            for k, v in order.itertuples(index=False, name=None)]


def _feature_map(data, path):
    from matplotlib.colors import LinearSegmentedColormap
    from .analysis import FEATURES

    fig, axes = plt.subplots(2, 3, figsize=(16.4, 13.3))
    fig.subplots_adjust(top=0.862, left=0.125, bottom=0.115, right=0.99, hspace=0.35, wspace=0.075)
    _final_title(fig, "Image features and gains over the noisy input",
                 "Spearman rank correlation   •   1,994 images per panel level   •   Balanced settings")
    colors = LinearSegmentedColormap.from_list("rho", ["#AD3546", "#FCFCFA", "#006F72"], N=257)
    for row, (field, label) in enumerate([("delta_psnr_db", "ΔPSNR"), ("delta_ssim", "ΔSSIM")]):
        for col, name in enumerate(FILTER_MARKERS):
            ax = axes[row, col]
            part = data[(data.metric == field) & (data.filter_name == name)]
            matrix = part.pivot(index=["noise_type", "noise_level"], columns="feature",
                                values="spearman_rho")[list(FEATURES)].sort_index()
            im = ax.imshow(matrix, aspect="auto", cmap=colors, vmin=-1, vmax=1)
            ax.set_title(f"{name.title()}   ·   {label}", color=METHOD_COLORS[name],
                         fontsize=13, pad=12, weight="bold")
            ax.set_xticks(range(4), ["Entropy", "Edge\ndensity", "Contrast", "Mean\nintensity"])
            ax.xaxis.tick_top()
            ax.set_yticks(range(10), _final_levels(part) if not col else [])
            ax.tick_params(length=0, pad=7, labelsize=10)
            for (i, j), v in np.ndenumerate(matrix.to_numpy()):
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=10.2,
                        color="white" if abs(v) >= 0.61 else INK)
            ax.axhline(4.5, color="#8DA6B7", lw=1.1)
            ax.spines[:].set_visible(False)
    bar = fig.add_axes([0.31, 0.055, 0.46, 0.016])
    fig.colorbar(im, cax=bar, orientation="horizontal", label="Spearman ρ")
    save_figure(fig, path)


def _edge_comparison(data, path):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.5), sharex="col")
    fig.subplots_adjust(left=0.135, top=0.79, bottom=0.095, right=0.98, hspace=0.47, wspace=0.3)
    _final_title(fig, "Sobel gradient preservation",
                 "210 evaluation images   •   10 per class   •   Balanced settings")
    names = list(METHOD_COLORS)
    for row, (kind, label) in enumerate([("gaussian", "Gaussian σ = 20"),
                                         ("salt_pepper", "Salt-and-pepper 5%")]):
        group = data[data.noise_type == kind].set_index("filter_name").loc[names]
        for col, (field, title) in enumerate([("mean_correlation", "Pearson r"),
                                               ("mean_mae", "Gradient MAE")]):
            ax = axes[row, col]
            bars = ax.barh(range(4), group[field], color=list(METHOD_COLORS.values()), height=.58)
            ax.bar_label(bars, fmt="%.4f" if not col else "%.2f", padding=5, color=INK)
            ax.set_title(f"{label}    ·    {title}", fontsize=12.5, pad=10, color=INK, weight="bold")
            ax.set_yticks(range(4), [n.title() for n in names])
            ax.invert_yaxis()
            ax.set_xlim(0, 1.12 if not col else data[field].max()*1.2)
            ax.tick_params(length=0, pad=6)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#DFE8ED")
            if row:
                ax.set_xlabel("Mean similarity (higher is better)" if not col
                              else "Mean absolute error (lower is better)", labelpad=8)
    save_figure(fig, path)


def _detail_grid(examples, scene, path):
    """Aynı sahnede aynı koordinatları ve ortak görüntüleme ölçeğini kullanır."""
    filename, images, maps = examples[scene, "gaussian"]
    fig, axes = plt.subplots(2, 5, figsize=(15.7, 7.4))
    fig.subplots_adjust(left=0.076, right=0.993, bottom=0.05, top=0.808, wspace=0.025, hspace=0.045)
    if scene == "harbor":
        title = "Harbor    ·    RGB images and Sobel gradient magnitude"
        note = f"{filename}    •    Gaussian noise σ = 20    •    Shared gradient scale from 0 to {max(a.max() for a in maps.values()):.1f}"
        sets, labels = (images, maps), ("RGB", "Sobel\nmagnitude")
        maximum = max(a.max() for a in maps.values())
    else:
        title = "Forest    ·    Texture detail under two noise conditions"
        note = f"{filename}    •    Same central 96 × 96 pixels    •    Balanced settings"
        sets = (images, examples[scene, "salt_pepper"][1])
        labels = ("Gaussian\nσ = 20", "Salt-and-\npepper 5%")
    _final_title(fig, title, note)
    for i, group in enumerate(sets):
        for j, (name, image) in enumerate(group.items()):
            ax = axes[i, j]
            if scene == "forest":
                h, w = image.shape[:2]
                image = image[h//2-48:h//2+48, w//2-48:w//2+48]
            if image.ndim == 2:
                ax.imshow(image, cmap="gray", vmin=0, vmax=maximum, interpolation="nearest")
            else:
                ax.imshow(image, interpolation="nearest")
            if not i:
                ax.set_title(name.title(), color=METHOD_COLORS.get(name, INK), fontsize=13,
                             pad=9, weight="bold")
            if not j:
                ax.text(-0.04, 0.5, labels[i], transform=ax.transAxes, ha="right", va="center",
                        weight="bold", fontsize=10.5, color=INK)
            ax.set_axis_off()
    save_figure(fig, path)


def _wins_plot(shares, path):
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.085, top=0.755, wspace=0.095)
    _final_title(fig, "Share of images with the highest quality score",
                 "1,994 images at each level   •   Balanced settings   •   Ties split equally")
    legend = [Patch(color=color, label="No filtering" if name == "noisy" else name.title())
              for name, color in METHOD_COLORS.items()]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(0.53, 0.86), ncol=4, frameon=False)
    data = pd.DataFrame(shares)
    for j, field in enumerate(["psnr_db", "ssim"]):
        ax = axes[j]
        part = data[data.metric == field].sort_values(["noise_type", "noise_level"])
        left = np.zeros(len(part))
        for name, color in METHOD_COLORS.items():
            widths = part[name].to_numpy()
            ax.barh(range(10), widths, left=left, height=0.72, color=color)
            for i, width in enumerate(widths):
                if width >= 0.094:
                    ax.text(left[i]+width/2, i, f"{width:.1%}", ha="center", va="center",
                            color="white", fontsize=9, weight="bold")
            left += widths
        ax.set_xlim(0, 1)
        ax.set_ylim(9.6, -0.6)
        ax.set_title("SSIM" if j else "PSNR", fontsize=14, pad=10, weight="bold", color=INK)
        ax.set_yticks(range(10), _final_levels(part) if not j else [])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.axhline(4.5, color="#9AB3C2", linewidth=1)
    save_figure(fig, path)


def _speed_plot(levels, path):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 8.5))
    fig.subplots_adjust(left=0.147, right=0.985, top=0.764, bottom=0.11, wspace=0.1)
    _final_title(fig, "Quality and speed of the Balanced filters",
                 "Independent evaluation   •   1,994 images per noise level   •   Median time on a log scale")
    handles = [Line2D([], [], color=METHOD_COLORS[k], marker=m, ls="none", markersize=8,
                      label=k.title()) for k, m in FILTER_MARKERS.items()]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="center", bbox_to_anchor=(0.54, 0.866))
    for j, (ax, field, label) in enumerate(zip(axes, ["mean_psnr_db", "mean_ssim", "median_time_ms"],
                                               ["Mean PSNR (dB)", "Mean SSIM", "Median time (ms)"])):
        for offset, (name, marker) in zip([-.17, 0, .17], FILTER_MARKERS.items()):
            part = levels[levels.filter_name == name].sort_values(["noise_type", "noise_level"])
            ax.scatter(part[field], np.arange(10)+offset, color=METHOD_COLORS[name], marker=marker,
                       s=55, edgecolor="white", lw=0.7)
        ax.set_yticks(range(10), _final_levels(levels) if not j else [])
        ax.set_ylim(9.55, -0.55)
        ax.set_title(label, fontsize=13, weight="bold", color=INK, pad=10)
        ax.set_xlabel("Lower is faster" if j == 2 else "Higher is better", labelpad=9)
        if j == 2:
            ax.set_xscale("log")
            ax.set_xticks([0.04, 0.1, 0.3, 1, 3, 6], ["0.04", "0.1", "0.3", "1", "3", "6"])
        ax.tick_params(length=0, pad=6, which="both")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE8ED")
        ax.spines[:].set_visible(False)
        for k in range(9):
            ax.axhline(k+.5, color="#9AB3C2" if k == 4 else "#DFE8ED", lw=1, zorder=0)
    save_figure(fig, path)


def final_figures(folder, classes, rho, edges, examples, shares, levels):
    """Dört sınıf haritasıyla altı tamamlayıcı şekli aynı klasörde toplar."""
    paths = _final_class_maps(folder, classes)
    paths.extend(folder / name for name in [
        "05_feature_correlation_heatmap.png", "06_edge_preservation_comparison.png",
        "07_sobel_edge_visual_comparison.png", "08_texture_preservation_comparison.png",
        "09_filter_win_distribution.png", "10_quality_speed_comparison.png"])
    with plt.rc_context({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "font.size": 11}):
        _feature_map(rho, paths[4])
        _edge_comparison(edges, paths[5])
        _detail_grid(examples, "harbor", paths[6])
        _detail_grid(examples, "forest", paths[7])
        _wins_plot(shares, paths[8])
        _speed_plot(levels, paths[9])
    return paths
