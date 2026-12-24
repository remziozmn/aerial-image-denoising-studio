"""Bağımsız değerlendirme tablolarını İngilizce başlıklarla 300 DPI PNG olarak sunar."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter
import numpy as np

from .filters import FILTER_NAMES
from .optimization import LEVEL
from .optimization_plots import _condition_label, _gain_label
from .visualization import (FILTER_MARKERS, INK, METHOD_COLORS, PILOT_NOISE, TEAL,
                            _level_labels, _pilot_axes, save_figure)


FILENAMES = (
    "01_gaussian_evaluation_psnr.png", "02_gaussian_evaluation_ssim.png",
    "03_salt_pepper_evaluation_psnr.png", "04_salt_pepper_evaluation_ssim.png",
    "05_baseline_vs_balanced_gaussian.png", "06_baseline_vs_balanced_salt_pepper.png",
    "07_evaluation_processing_time.png", "08_evaluation_quality_time_tradeoff.png",
    "09_evaluation_improvement_rates.png", "10_pilot_vs_evaluation.png",
    "11_evaluation_metric_disagreement.png", "12_evaluation_summary_table.png",
)
METRICS = [("psnr_db", "PSNR (dB)", 3), ("ssim", "SSIM", 4)]


def _title(fig, title, note):
    height = fig.get_figheight()
    fig.suptitle(title, y=1-0.06/height, color=INK, weight="bold", fontsize=18)
    fig.text(0.5, 1-0.53/height, "Independent evaluation    •    1994 images    •    "+note,
             ha="center", color="#40586B", fontsize=11)


def _cell_table(ax, rows, headers, widths=None, size=10.5):
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths,
                     cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(size)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not i else "#EDF4F7" if i % 2 else "#F6F9FB")
        if not i:
            cell.set_text_props(weight="bold", color="white")
    return table


def _quality(levels, kind, metric, label, digits, path):
    selected = levels[(levels.noise_type == kind)
                      & levels.selection_criterion.isin(["noisy", "balanced"])]
    matrix = selected.pivot(index="noise_level", columns="filter_name", values="mean_"+metric)
    levels_x = matrix.index
    ticks = _level_labels(kind, levels_x)
    fig, (ax, numbers) = plt.subplots(2, 1, figsize=(11, 7.9), height_ratios=[3.3, 1.3])
    fig.subplots_adjust(top=0.80, bottom=0.025, left=0.095, right=0.977, hspace=0.41)
    _title(fig, f"{PILOT_NOISE[kind]}    ·    Mean {label}",
           "Noisy input and Balanced settings selected on the pilot")
    _pilot_axes(ax)
    rows = []
    for name, color in METHOD_COLORS.items():
        values = matrix[name]
        ax.plot(levels_x, values, color=color, marker=FILTER_MARKERS.get(name, "^"),
                ls="--" if name == "noisy" else "-", lw=2.3, markersize=7.8,
                markeredgecolor="white", markeredgewidth=0.75, label=name.title())
        rows.append([name.title(), *[f"{v:.{digits}f}" for v in values]])
    ax.set_xticks(levels_x, ticks)
    ax.margins(x=0.04, y=0.10)
    ax.set_xlabel("Noise standard deviation (σ)" if kind == "gaussian" else "Impulse density",
                  labelpad=7)
    ax.set_ylabel("Mean "+label, labelpad=9)
    fig.legend(loc="center", bbox_to_anchor=(0.53, 0.875), ncol=4, frameon=False)
    table = _cell_table(numbers, rows, ["Method", *ticks], [0.20]+[0.16]*5)
    for i, color in enumerate(METHOD_COLORS.values(), 1):
        table[i, 0].set_facecolor(color)
        table[i, 0].set_text_props(color="white", weight="bold")
    save_figure(fig, path)


def _baseline(pairs, kind, path):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.1), sharey="row")
    fig.subplots_adjust(left=0.065, right=0.987, top=0.806, bottom=0.14, hspace=0.64, wspace=0.105)
    _title(fig, f"{PILOT_NOISE[kind]}    ·    Baseline and Balanced quality",
           "The strips show Balanced minus baseline at each level")
    handles = [Line2D([], [], ls="--", color=INK, marker="s", markerfacecolor="white",
                      label="Baseline"), Line2D([], [], color=INK, marker="o", label="Balanced")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.52, 0.90), frameon=False, ncol=2)
    for col, name in enumerate(FILTER_NAMES):
        color = METHOD_COLORS[name]
        rows = pairs[(pairs.noise_type == kind) & (pairs.filter_name == name)].sort_values("noise_level")
        x = rows.noise_level
        ticks = _level_labels(kind, x)
        for row, (field, label, digits) in enumerate(METRICS):
            ax = axes[row, col]
            _pilot_axes(ax)
            ax.set_title(name.title(), color=color, weight="bold", pad=9, fontsize=13)
            ax.plot(x, rows["baseline_"+field], ls="--", marker="s", color=color, lw=2,
                    markerfacecolor="white", markersize=9)
            ax.plot(x, rows["optimized_"+field], marker="o", color=color, lw=2, markersize=5)
            ax.set_xticks(x, ticks)
            ax.margins(x=0.075, y=0.15)
            if col == 0:
                ax.set_ylabel("Mean "+label, labelpad=9)
            gains = rows["ssim_gain" if row else "psnr_gain_db"].to_numpy()
            table = ax.table(cellText=[ticks, [_gain_label(v, digits) for v in gains]],
                             cellLoc="center", bbox=[0, -0.36, 1, 0.216])
            table.auto_set_font_size(False)
            table.set_fontsize(9.5)
            for (i, j), cell in table.get_celld().items():
                cell.set_edgecolor("white")
                cell.set_facecolor(color if not i else "#EEF4F6")
                if not i:
                    cell.set_text_props(weight="bold", color="white")
                elif gains[j] < 0:
                    cell.set_text_props(weight="bold", color="#A32543")
    fig.text(0.526, 0.015, "Noise standard deviation (σ)" if kind == "gaussian"
             else "Impulse density", ha="center", color=INK)
    save_figure(fig, path)


def _timing(levels, path):
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 7))
    fig.subplots_adjust(left=0.137, right=0.99, top=0.785, bottom=0.123, wspace=0.065)
    _title(fig, "Median processing time by filter and selection criterion",
           "Milliseconds per image    •    Five calls per distinct setting")
    roles = ["baseline", "psnr", "ssim", "balanced"]
    for col, name in enumerate(FILTER_NAMES):
        ax = axes[col]
        ax.set_title(name.title(), color=METHOD_COLORS[name], weight="bold", fontsize=14, pad=12)
        matrix = levels[levels.filter_name == name].pivot(
            index=LEVEL, columns="selection_criterion", values="median_time_ms")[roles]
        rows = [[f"{v:.4f}" for v in line] for line in matrix.to_numpy()]
        table = _cell_table(ax, rows, ["Baseline", "PSNR", "SSIM", "Balanced"])
        for (i, j), cell in table.get_celld().items():
            cell.set_facecolor(METHOD_COLORS[name] if not i else "#EDF4F7" if i <= 5 else "#FCF1E7")
            if j == 0 and i:
                cell.set_text_props(weight="bold")
        if col == 0:
            for i, key in enumerate(matrix.index):
                ax.text(-0.04, 1-(i+1.5)/11, _condition_label(*key), ha="right", va="center",
                        transform=ax.transAxes, fontsize=10.6)
    fig.text(0.52, 0.045, "Each cell is the median of image medians. "
             "Identical settings within a condition share one measurement group.", ha="center")
    save_figure(fig, path)


def _tradeoff(pairs, path):
    fig, axes = plt.subplots(5, 4, figsize=(16.5, 13.6), sharex=True)
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.073, top=0.826, wspace=0.235, hspace=0.45)
    _title(fig, "Image quality and processing time by noise level",
           "Common logarithmic time axis    •    Vertical scales vary by panel")
    handles = [Line2D([], [], color=METHOD_COLORS[m], lw=3.5, label=m.title()) for m in FILTER_NAMES]
    handles += [Line2D([], [], color=INK, linestyle="none", marker=m, markersize=8,
                       markerfacecolor="none" if m == "s" else INK, label=role)
                for role, m in [("Baseline", "s"), ("Balanced", "o")]]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.52, 0.92), ncol=5, frameon=False)
    times = pairs[["optimized_median_time_ms", "baseline_median_time_ms"]].to_numpy()
    low, high = times.min()*0.75, times.max()*1.36
    ticks = [m*10.0**p for p in range(-5, 5) for m in (1, 2, 5) if low < m*10.0**p < high]
    for side, (kind, title) in enumerate(PILOT_NOISE.items()):
        subset = pairs[pairs.noise_type == kind]
        fig.text(0.273+0.492*side, 0.87, title, weight="bold", color=INK, ha="center", fontsize=14)
        for row, (level, panel) in enumerate(subset.groupby("noise_level")):
            level_label = f"σ = {level:g}" if not side else f"{level:.0%}"
            for j, (metric, label, _) in enumerate(METRICS):
                ax = axes[row, 2*side+j]
                _pilot_axes(ax)
                ax.set_title(f"{level_label}    ·    Mean {label}", fontsize=11.5, color=INK,
                             weight="bold", pad=7)
                for record in panel.itertuples():
                    color = METHOD_COLORS[record.filter_name]
                    x = [record.baseline_median_time_ms, record.optimized_median_time_ms]
                    y = [getattr(record, prefix+metric) for prefix in ("baseline_", "optimized_")]
                    ax.plot(x, y, lw=1.1, color=color, alpha=0.55)
                    ax.plot(x[0], y[0], color=color, marker="s", markerfacecolor="white",
                            markersize=9, markeredgewidth=1.25)
                    ax.plot(x[1], y[1], color=color, marker="o", markersize=5.7)
                ax.set_xscale("log")
                ax.set_xticks(ticks)
                ax.set_xlim(low, high)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.tick_params(axis="x", which="minor", length=0)
                ax.tick_params(labelsize=9.5)
                ax.margins(y=0.18)
    fig.text(0.52, 0.023, "Median processing time per image (ms, log scale)", ha="center")
    save_figure(fig, path)


def _matrices(data, fields, title, note, path, signed):
    """Oranları ortak, farklı ölçü birimlerindeki değişimleri ayrı ölçeklerde gösterir."""
    n = len(fields)
    fig, axes = plt.subplots(1, n, figsize=(14.8 if n == 3 else 13.8, 8.0))
    fig.subplots_adjust(left=0.145, right=0.99, top=0.781, bottom=0.185, wspace=0.10)
    _title(fig, title, note)
    colors = ["#B73752", "#FBFBFA", "#006F72"] if signed else ["#F5FBFC", "#96D5D0", "#005355"]
    cmap = LinearSegmentedColormap.from_list("difference", colors)
    for i, (ax, (field, heading, digits)) in enumerate(zip(axes, fields)):
        m = data.pivot(index=LEVEL, columns="filter_name", values=field)[list(FILTER_NAMES)]
        values = m.to_numpy()
        limit = float(np.abs(values).max()) or 1.0
        norm = Normalize(-limit, limit) if signed else Normalize(0, 1)
        im = ax.imshow(values, norm=norm, cmap=cmap, aspect="auto")
        ax.set_title(heading, weight="bold", color=INK, fontsize=13, pad=12)
        ax.set_yticks(range(len(m)), [_condition_label(*key) for key in m.index] if i == 0 else [])
        ax.set_xticks(range(3), [name.title() for name in FILTER_NAMES], weight="bold", fontsize=10.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=8)
        for label, name in zip(ax.get_xticklabels(), FILTER_NAMES):
            label.set_color(METHOD_COLORS[name])
        for (r, c), value in np.ndenumerate(values):
            text = _gain_label(value, digits) if signed else f"{value:.1%}"
            dark = abs(norm(value)-0.5) > 0.34 if signed else value > 0.72
            ax.text(c, r, text, color="white" if dark else INK, ha="center", va="center", fontsize=10)
        ax.axhline(4.5, color="#9AB3C2", linewidth=1.2)
        ax.spines[:].set_visible(False)
        box = ax.get_position()
        if signed:
            bar = fig.add_axes([box.x0, 0.106, box.width, 0.022])
            fig.colorbar(im, cax=bar, orientation="horizontal")
    if not signed:
        bar = fig.add_axes([0.32, 0.105, 0.50, 0.022])
        fig.colorbar(im, cax=bar, orientation="horizontal", format=PercentFormatter(1, decimals=0))
    save_figure(fig, path)


def _disagreement(levels, path):
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 7.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.147, right=0.98, top=0.757, bottom=0.127, wspace=0.11)
    _title(fig, "When PSNR and SSIM move in opposite directions",
           "Balanced settings compared with the noisy input")
    maximum = levels.metric_disagreement_rate.max()
    for i, (ax, name) in enumerate(zip(axes, FILTER_NAMES)):
        part = levels[levels.filter_name == name].sort_values(LEVEL)
        y = np.arange(len(part))
        # İkisi de yükselenler çıkarıldıktan sonra sıfır değişimleri ayrıca dışla.
        first = part.psnr_up_ssim_down_rate.to_numpy()
        second = part.psnr_down_ssim_up_rate.to_numpy()
        ax.set_title(name.title(), color=METHOD_COLORS[name], weight="bold", fontsize=14, pad=13)
        ax.barh(y, first, color=TEAL, height=0.56, label="PSNR increases, SSIM decreases")
        ax.barh(y, second, color="#C85817", height=0.56, left=first,
                label="PSNR decreases, SSIM increases")
        ax.set_yticks(y, [_condition_label(r.noise_type, r.noise_level) for r in part.itertuples()])
        for j, value in enumerate(first+second):
            ax.text(value+0.021*maximum, j, f"{value:.1%}", ha="left", va="center", fontsize=10)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.axhline(4.5, color="#A7BCCA", lw=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.grid(axis="x", color="#E0E9ED")
        ax.set_axisbelow(True)
    axes[0].set_xlim(0, max(0.01, 1.24*maximum))
    axes[0].invert_yaxis()
    axes[0].set_ylim(9.6, -0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.52, 0.864),
               ncol=2, frameon=False)
    fig.text(0.56, 0.032, "Share of images at each noise level", ha="center")
    save_figure(fig, path)


def _winners(best, path):
    data = best[best.scope == "all_filters"].sort_values(LEVEL)
    fig, ax = plt.subplots(figsize=(15.8, 7.5))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.163, top=0.82)
    _title(fig, "Highest mean quality and shortest median time",
           "All frozen filter settings    •    Each shared result counted once")
    rows = []
    for r in data.itertuples():
        rows.append([_condition_label(r.noise_type, r.noise_level),
                     r.best_psnr_ids, f"{r.mean_psnr_db:.3f}", r.best_ssim_ids, f"{r.mean_ssim:.4f}",
                     r.best_mse_ids, f"{r.mean_mse:.3f}", r.best_time_ids, f"{r.median_time_ms:.4f}"])
    table = _cell_table(ax, rows, ["Noise condition", "ID", "PSNR (dB)", "ID", "SSIM",
                                   "ID", "MSE", "ID", "Time (ms)"], [0.184]+[0.102]*8, size=11)
    names = {m[0].upper(): m for m in FILTER_NAMES}
    for (i, j), cell in table.get_celld().items():
        if i:
            cell.set_facecolor("#EDF4F7" if i <= 5 else "#FCF1E7")
            if j % 2:
                pid = rows[i-1][j]
                cell.set_text_props(color=METHOD_COLORS[names[pid[0]]], weight="bold")
    for i, name in enumerate(FILTER_NAMES):
        fig.text(0.337+0.166*i, 0.094, f"{name[0].upper()}   {name.title()}",
                 weight="bold", color=METHOD_COLORS[name], ha="center", fontsize=12)
    fig.text(0.5, 0.038, "Each metric has its own winner. The unfiltered input is excluded. "
             "IDs refer to the pilot parameter grid.", ha="center", fontsize=10.8)
    save_figure(fig, path)


def create_figures(tables, folder):
    """Görseller için yalnızca gerçek deney özetlerini ve ölçülen değişimleri kullanır."""
    levels = tables["evaluation_noise_level_summary"]
    paired = tables["evaluation_baseline_vs_optimized"]
    differences = tables["pilot_vs_evaluation"]
    pairs = paired[paired.selection_criterion == "balanced"]
    balanced = levels[levels.selection_criterion == "balanced"].copy()
    # Farklı rollerin aynı sonucu paylaşması yön sayımlarını etkilemez.
    disagreement = tables["evaluation_metric_disagreement"]
    directions = disagreement[disagreement.selection_criterion.str.split("|", regex=False)
                               .map(lambda roles: "balanced" in roles)]
    for name, indicator in (("psnr_up_ssim_down_rate", "psnr_improved"),
                            ("psnr_down_ssim_up_rate", "ssim_improved")):
        keys = [*LEVEL, "filter_name"]
        counts = directions.groupby(keys)[indicator].sum()
        aligned = counts.reindex(balanced.set_index(keys).index, fill_value=0)
        balanced[name] = aligned.to_numpy() / balanced.sample_count
    paths = [folder / filename for filename in FILENAMES]
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white"}):
        for i, kind in enumerate(PILOT_NOISE):
            for j, metric in enumerate(METRICS):
                _quality(levels, kind, *metric, paths[2*i+j])
            _baseline(pairs, kind, paths[4+i])
        _timing(levels, paths[6])
        _tradeoff(pairs, paths[7])
        _matrices(balanced, [("psnr_improvement_rate", "Higher PSNR", 1),
                             ("ssim_improvement_rate", "Higher SSIM", 1),
                             ("joint_improvement_rate", "Both higher", 1)],
                  "Share of images improved by filtering",
                  "Balanced settings compared with the noisy input", paths[8], False)
        _matrices(differences[differences.selection_criterion == "balanced"],
                  [("psnr_difference_db", "Mean PSNR difference (dB)", 3),
                   ("ssim_difference", "Mean SSIM difference", 4)],
                  "Quality difference between the evaluation and pilot samples",
                  "Evaluation minus pilot (105 images)    •    Same Balanced settings",
                  paths[9], True)
        _disagreement(balanced, paths[10])
        _winners(tables["evaluation_best_methods"], paths[11])
    return list(FILENAMES)
