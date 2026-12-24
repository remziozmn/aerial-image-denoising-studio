"""Aşama 7 için yalnızca doğrulanmış tablolardan pilot optimizasyon grafikleri üretir."""

import json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

from .filters import FILTER_NAMES
from .optimization import LEVEL
from .visualization import INK, METHOD_COLORS, PILOT_NOISE, _level_labels, _pilot_axes, save_figure


FILENAMES = (
    "01_gaussian_parameter_heatmaps.png", "02_gaussian_ssim_heatmaps.png",
    "03_median_kernel_vs_psnr.png", "04_median_kernel_vs_ssim.png",
    "05_bilateral_sigma_color_analysis.png", "06_bilateral_sigma_space_analysis.png",
    "07_bilateral_diameter_analysis.png",
    "08_gaussian_noise_baseline_vs_optimized_psnr.png",
    "09_gaussian_noise_baseline_vs_optimized_ssim.png",
    "10_salt_pepper_baseline_vs_optimized_psnr.png",
    "11_salt_pepper_baseline_vs_optimized_ssim.png",
    "12_selected_parameters_processing_time.png", "13_optimization_gain_heatmap.png",
    "14_quality_time_tradeoff.png", "15_optimized_parameter_summary.png",
)
QUALITY = {"psnr_db": "PSNR (dB)", "ssim": "Structural Similarity (SSIM)"}
KINDS = ("gaussian", "salt_pepper")
ROLES = {"baseline": "Baseline", "psnr": "PSNR", "ssim": "SSIM", "balanced": "Balanced"}


def _title(fig, title, note):
    height = fig.get_figheight()
    fig.suptitle(title, y=1-0.06/height, color=INK, fontsize=18, weight="bold")
    fig.text(0.5, 1-0.52/height, f"Pilot optimization    •    105 images    •    {note}",
             ha="center", color="#40586B", fontsize=10.8)


def _condition_label(kind, level):
    return f"Gaussian  σ = {level:g}" if kind == "gaussian" else f"Salt-and-pepper  {level:.0%}"


def _gain_label(value, digits):
    """Küçük kazanım ve kayıpları yuvarlama sonucu sıfır gibi göstermez."""
    if value == 0:
        return "0"
    if round(value, digits) == 0:
        return f"{value:+.1e}"
    return f"{value:+.{digits}f}"


def _numbers(ax, values, norm, digits, signed=False):
    """Koyu hücrelerde açık renkli yazı kullanır."""
    for (i, j), value in np.ndenumerate(values):
        dark = abs(norm(value)-0.5) > 0.33 if signed else norm(value) > 0.64
        text = _gain_label(value, digits) if signed else f"{value:.{digits}f}"
        loss = signed and value < 0
        ax.text(j, i, text, color="white" if dark else "#9B1F37" if loss else INK,
                weight="bold" if loss else "normal",
                ha="center", va="center", fontsize=9.7)


def _gaussian_maps(data, metric, path):
    field = "mean_" + metric
    name = "PSNR" if metric == "psnr_db" else "Structural Similarity (SSIM)"
    fig, axes = plt.subplots(5, 2, figsize=(12.6, 15.2))
    fig.subplots_adjust(left=0.068, right=0.991, bottom=0.114, top=0.91, wspace=0.17, hspace=0.52)
    _title(fig, f"Gaussian filter    ·    Mean {name} by kernel and spatial σ",
           "Rows show kernel width   •   Columns show filter σ   •   Outlines mark maxima")
    colors = LinearSegmentedColormap.from_list("teal", ["#F3FAFB", "#9BDAD5", "#005355"])
    norm = Normalize(data[field].min(), data[field].max())
    for col, kind in enumerate(KINDS):
        for row, (level, group) in enumerate(data[data.noise_type == kind].groupby("noise_level")):
            ax = axes[row, col]
            matrix = group.pivot(index="kernel_size", columns="sigma_x", values=field)
            values = matrix.to_numpy()
            im = ax.imshow(values, norm=norm, cmap=colors, aspect="auto")
            ax.set_xticks(range(6), [f"{v:g}" for v in matrix.columns])
            ax.set_yticks(range(4), [f"{k:g} × {k:g}" for k in matrix.index])
            ax.tick_params(length=0, pad=5, labelsize=10)
            ax.set_title(_condition_label(kind, level), weight="bold", color=INK, fontsize=12, pad=7)
            ax.spines[:].set_visible(False)
            _numbers(ax, values, norm, 2 if metric == "psnr_db" else 4)
            for i, j in np.argwhere(values == values.max()):
                ax.add_patch(Rectangle((j-0.48, i-0.47), 0.96, 0.94, fill=False,
                                       edgecolor="#DB812D", linewidth=2.1))
    bar = fig.add_axes([0.235, 0.054, 0.56, 0.013])
    fig.colorbar(im, cax=bar, orientation="horizontal", label="Mean " + QUALITY[metric])
    save_figure(fig, path)


def _parameter_lines(data, field, xlabel, method, metrics, note, path):
    """Bilateral etkileri için diğer iki eksenin tüm adaylarına eşit ağırlık verir."""
    n = len(metrics)
    fig, axes = plt.subplots(n, 2, figsize=(13.2, 6.35 if n == 1 else 10.1),
                             sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.087, right=0.984, top=0.765 if n == 1 else 0.844,
                        bottom=0.225 if n == 1 else 0.146, hspace=0.33, wspace=0.10)
    target = "mean " + QUALITY[metrics[0]] if n == 1 else "mean PSNR and SSIM"
    _title(fig, f"{method.title()} filter    ·    {xlabel} and {target}", note)
    colors = (["#B65B12", "#DA8828", "#C04916", "#8D381F", "#582520"] if method == "median"
              else ["#A38BCD", "#8464B2", "#664396", "#49306F", "#271742"])
    for col, kind in enumerate(KINDS):
        part = data[data.noise_type == kind]
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            _pilot_axes(ax)
            matrix = part.pivot_table(index=field, columns="noise_level",
                                      values="mean_" + metric, aggfunc="mean")
            labels = _level_labels(kind, matrix.columns)
            for i, level in enumerate(matrix.columns):
                ax.plot(matrix.index, matrix[level], marker="os^DX"[i], linewidth=2.0,
                        color=colors[i], markersize=6.7, markeredgecolor="white", markeredgewidth=0.6,
                        label=("σ " if kind == "gaussian" else "") + labels[i])
            ax.set_xticks(matrix.index, [f"{v:g}" for v in matrix.index])
            ax.set_xlabel(xlabel, labelpad=7)
            ax.margins(y=0.09)
            if col == 0:
                ax.set_ylabel("Mean " + QUALITY[metric], labelpad=9)
            if row == 0:
                ax.set_title(PILOT_NOISE[kind], fontsize=13, pad=11, weight="bold", color=INK)
            if row == n-1:
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=5, frameon=False,
                          fontsize=10, handlelength=1.3, columnspacing=1.08, handletextpad=0.35)
    save_figure(fig, path)


def _baseline_lines(comparison, kind, metric, path):
    data = comparison[(comparison.noise_type == kind) & (comparison.criterion == "balanced")]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 6.9), sharey=True)
    fig.subplots_adjust(left=0.064, right=0.98, top=0.736, bottom=0.27, wspace=0.09)
    _title(fig, f"{PILOT_NOISE[kind]}    ·    Mean {QUALITY[metric]} before and after selection",
           "Signed changes below each panel compare Balanced with the same filter’s baseline")
    styles = [("noisy", "Noisy", "^", ":"), ("baseline", "Baseline", "s", "--"),
              ("optimized", "Balanced", "o", "-")]
    handles = [Line2D([], [], marker=marker, color=METHOD_COLORS.get(key, INK), linestyle=line,
                      markerfacecolor="white" if key == "baseline" else METHOD_COLORS.get(key, INK),
                      label=label) for key, label, marker, line in styles]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.856))
    for ax, method in zip(axes, FILTER_NAMES):
        group = data[data.filter_name == method].sort_values("noise_level")
        x = group.noise_level
        ticks = _level_labels(kind, x)
        color = METHOD_COLORS[method]
        _pilot_axes(ax)
        ax.set_title(method.title(), color=color, weight="bold", pad=10)
        for key, _, marker, line in styles:
            ink = METHOD_COLORS["noisy"] if key == "noisy" else color
            ax.plot(x, group[key + "_" + metric], color=ink, linestyle=line, marker=marker,
                    linewidth=2, markersize=8 if key == "baseline" else 5,
                    markerfacecolor="white" if key == "baseline" else ink)
        ax.set_xticks(x, ticks)
        ax.set_xlabel("Noise σ" if kind == "gaussian" else "Impulse density")
        ax.margins(x=0.06, y=0.11)
        digits = 3 if metric == "psnr_db" else 4
        gains = group["psnr_gain_db" if metric == "psnr_db" else "ssim_gain"]
        values = [_gain_label(v, digits) for v in gains]
        table = ax.table(cellText=[ticks, values], cellLoc="center", bbox=[0, -0.49, 1, 0.235])
        table.auto_set_font_size(False)
        table.set_fontsize(9.6)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(color if not i else "#EFF5F7")
            if not i:
                cell.set_text_props(weight="bold", color="white")
            elif gains.iloc[j] < 0:
                cell.set_text_props(weight="bold", color="#A52C43")
    axes[0].set_ylabel("Mean " + QUALITY[metric], labelpad=10)
    save_figure(fig, path)


def _condition_matrix(table, field):
    matrix = table.pivot(index=LEVEL, columns="filter_name", values=field)
    return matrix[list(FILTER_NAMES)].sort_index()


def _timing_table(comparison, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.9))
    fig.subplots_adjust(left=0.13, right=0.991, top=0.78, bottom=0.12, wspace=0.07)
    _title(fig, "Median processing time by selection criterion",
           "Milliseconds per image   •   All four roles measured in one serial session")
    for idx, (ax, method) in enumerate(zip(axes, FILTER_NAMES)):
        ax.set_axis_off()
        color = METHOD_COLORS[method]
        ax.set_title(method.title(), fontsize=14, color=color, weight="bold", pad=10)
        part = comparison[comparison.filter_name == method]
        times = part.pivot(index=LEVEL, columns="criterion", values="optimized_median_time_ms")
        times["baseline"] = part.groupby(LEVEL).baseline_median_time_ms.first()
        values = times[list(ROLES)].to_numpy()
        labels = [[f"{v:.4f}" for v in row] for row in values]
        table = ax.table(cellText=labels, colLabels=list(ROLES.values()), cellLoc="center",
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10.5)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(color if not i else "#EDF4F7" if i <= 5 else "#FCF2E9")
            if i == 0:
                cell.set_text_props(color="white", weight="bold")
            elif j == 0:
                cell.set_text_props(weight="bold")
        if idx == 0:
            for i, key in enumerate(times.index):
                ax.text(-0.035, 1-(i+1.5)/11, _condition_label(*key), ha="right", va="center",
                        transform=ax.transAxes, fontsize=10)
    fig.text(0.53, 0.043, "Each value is the median of 105 image medians. "
             "Roles that select the same candidate share its timing.", ha="center", fontsize=10.5)
    save_figure(fig, path)


def _gain_maps(comparison, path):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 7.8))
    fig.subplots_adjust(left=0.155, right=0.993, top=0.782, bottom=0.18, wspace=0.155)
    _title(fig, "Quality gains over baseline with Balanced parameters",
           "Positive values indicate improvement   •   Each metric has its own color scale")
    data = comparison[comparison.criterion == "balanced"]
    colors = LinearSegmentedColormap.from_list("gain", ["#B73752", "#FBFBFA", "#006F72"])
    for index, (ax, field, name) in enumerate(zip(
        axes, ["psnr_gain_db", "ssim_gain"], ["ΔPSNR (dB)", "ΔSSIM"]
    )):
        matrix = _condition_matrix(data, field)
        values = matrix.to_numpy()
        limit = float(np.abs(values).max()) or 1.0
        norm = Normalize(-limit, limit)
        im = ax.imshow(values, norm=norm, cmap=colors, aspect="auto")
        ax.set_xticks(range(3), [m.title() for m in matrix.columns], weight="bold")
        ax.xaxis.tick_top()
        ax.set_yticks(range(10), [_condition_label(*key) for key in matrix.index] if not index else [])
        ax.tick_params(length=0, pad=9)
        ax.set_title(name, color=INK, fontsize=13, weight="bold", pad=12)
        for label, method in zip(ax.get_xticklabels(), matrix.columns):
            label.set_color(METHOD_COLORS[method])
        _numbers(ax, values, norm, 3 if not index else 4, signed=True)
        ax.axhline(4.5, color="#9CB3C1", linewidth=1.3)
        ax.spines[:].set_visible(False)
        bounds = ax.get_position()
        bar = fig.add_axes([bounds.x0, 0.098, bounds.width, 0.021])
        fig.colorbar(im, cax=bar, orientation="horizontal")
    save_figure(fig, path)


def _tradeoff(timings, path):
    """Yakın sonuçları ayırt edebilmek için her gürültü düzeyini ayrı bir satıra yerleştirir."""
    fig, axes = plt.subplots(5, 4, figsize=(16.4, 13.4), sharex=True)
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.073, top=0.815, wspace=0.235, hspace=0.45)
    _title(fig, "Image quality and processing time by noise level",
           "One point per distinct setting in each panel   •   Vertical scales vary by panel")
    markers = {"Baseline only": "x", "PSNR only": "^", "SSIM only": "s",
               "Balanced only": "D", "Shared selection": "o"}
    handles = [Line2D([], [], color=METHOD_COLORS[m], lw=3.5, label=m.title()) for m in FILTER_NAMES]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.938))
    handles = [Line2D([], [], color=INK, linestyle="none", marker=m, label=role,
                      markerfacecolor="none" if m in ("o", "s") else INK)
               for role, m in markers.items()]
    fig.legend(handles=handles, frameon=False, ncol=5, loc="center", bbox_to_anchor=(0.5, 0.907),
               handletextpad=0.3, columnspacing=1.35)
    times = timings.median_time_ms
    lo, hi = times.min()*0.76, times.max()*1.35
    ticks = [m*10.0**p for p in range(-5, 5) for m in (1, 2, 5) if lo < m*10.0**p < hi]
    for side, kind in enumerate(KINDS):
        subset = timings[timings.noise_type == kind]
        fig.text(0.273 + 0.492*side, 0.862, PILOT_NOISE[kind], fontsize=14, color=INK,
                 ha="center", weight="bold")
        for row, (level, panel) in enumerate(subset.groupby("noise_level")):
            noise = f"σ = {level:g}" if kind == "gaussian" else f"{level:.0%}"
            for j, (metric, label) in enumerate(zip(QUALITY, ("PSNR (dB)", "SSIM"))):
                ax = axes[row, side*2+j]
                _pilot_axes(ax)
                ax.set_title(f"{noise}    ·    Mean {label}", fontsize=11.5, color=INK,
                             weight="bold", pad=7)
                for item in panel.itertuples():
                    label_role = "Shared selection" if "|" in item.roles else ROLES[item.roles]+" only"
                    marker = markers[label_role]
                    color = METHOD_COLORS[item.filter_name]
                    # Yakın ölçümlerde içteki işareti kapatmamak için açık semboller kullan.
                    outline = marker in ("o", "s", "x")
                    ax.plot(item.median_time_ms, getattr(item, "mean_"+metric), linestyle="none",
                            marker=marker, markersize=9 if outline else 6, color=color,
                            markerfacecolor="none" if outline else color,
                            markeredgewidth=1.4 if outline else 0.5,
                            markeredgecolor=color if outline else "white", alpha=0.92)
                ax.set_xscale("log")
                ax.set_xticks(ticks)
                ax.set_xlim(lo, hi)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.tick_params(axis="x", which="minor", length=0)
                ax.tick_params(labelsize=9.5)
                ax.margins(y=0.18)
    fig.text(0.52, 0.02, "Median processing time per image (ms, log scale)",
             ha="center", color=INK, fontsize=12)
    save_figure(fig, path)


def _selection_table(comparison, path):
    data = comparison[comparison.criterion == "balanced"]
    rows = []
    for (kind, level), group in data.groupby(LEVEL):
        row = [_condition_label(kind, level)]
        for method in FILTER_NAMES:
            selected = group[group.filter_name == method].iloc[0]
            params = json.loads(selected.optimized_parameters)
            if method == "bilateral":
                description = (f"{params['diameter']}   /   {params['sigma_color']:g}   /   "
                               f"{params['sigma_space']:g}")
            else:
                k = params["kernel_size"]
                description = f"{k} × {k}"
                if method == "gaussian":
                    description += f"   /   {params['sigma_x']:g}"
            row.extend([selected.optimized_parameter_id, description])
        rows.append(row)
    fig, ax = plt.subplots(figsize=(14.2, 6.7))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.135, top=0.785)
    ax.set_axis_off()
    _title(fig, "Balanced parameter selections by noise condition",
           "Each filter was ranked separately   •   The noise type and level were known")
    headers = ["Noise condition", "ID", "Kernel  /  σ", "ID", "Kernel", "ID", "d  /  σ color  /  σ space"]
    widths = [0.18, 0.09, 0.17, 0.09, 0.12, 0.09, 0.26]
    table = ax.table(cellText=rows, colLabels=headers, colWidths=widths, cellLoc="center",
                     bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        color = METHOD_COLORS[FILTER_NAMES[(j-1)//2]] if j else INK
        cell.set_edgecolor("white")
        cell.set_facecolor(color if not i else "#EFF5F7" if i <= 5 else "#FBF3EC")
        if not i:
            cell.set_text_props(weight="bold", color="white")
        elif j % 2:
            cell.set_text_props(weight="bold", color=color)
    for name, pos in zip(FILTER_NAMES, [0.31, 0.545, 0.825]):
        ax.text(pos, 1.043, name.title(), ha="center", transform=ax.transAxes, fontsize=13,
                color=METHOD_COLORS[name], weight="bold")
    fig.text(0.5, 0.053, "Gaussian σ applies to both axes. Bilateral d is the neighborhood diameter."
             "   •   Independent evaluation is pending.", ha="center", fontsize=10.5)
    save_figure(fig, path)


def create_optimization_figures(summary, comparison, timings, output):
    """Açık örneklem kapsamı ve aynı renklerle on beş PNG üretir."""
    paths = [output / name for name in FILENAMES]
    with plt.rc_context({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "white"}):
        for i, metric in enumerate(QUALITY):
            _gaussian_maps(summary[summary.filter_name == "gaussian"], metric, paths[i])
            _parameter_lines(summary[summary.filter_name == "median"], "kernel_size",
                             "Kernel width (pixels)", "median", [metric],
                             "Each line represents one noise level", paths[i+2])
        for i, (field, label, note) in enumerate([
            ("sigma_color", "Color sigma", "Averaged over 4 diameters × 4 spatial σ values"),
            ("sigma_space", "Spatial sigma (pixels)", "Averaged over 4 diameters × 7 color σ values"),
            ("diameter", "Diameter (pixels)", "Averaged over 7 color σ × 4 spatial σ values"),
        ], 4):
            _parameter_lines(summary[summary.filter_name == "bilateral"], field, label,
                             "bilateral", list(QUALITY), note, paths[i])
        for i, kind in enumerate(KINDS):
            for j, metric in enumerate(QUALITY):
                _baseline_lines(comparison, kind, metric, paths[7+2*i+j])
        _timing_table(comparison, paths[11])
        _gain_maps(comparison, paths[12])
        _tradeoff(timings, paths[13])
        _selection_table(comparison, paths[14])
    return list(FILENAMES)
