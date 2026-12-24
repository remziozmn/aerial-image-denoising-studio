"""Kayıtlı pilot, bağımsız değerlendirme ve son analiz sonuçlarının etkileşimli görünümü."""

import json
import math

from matplotlib.image import imread
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QGridLayout, QTabBar, QWidget

from .controls import (
    ALL, METHODS, METRICS, MODES, NOISES, TIME, Table, box, caption, card, choose, level_name,
    params_text, select,
)
from .data import ROOT
from .evidence import matching, rank
from .plots import Plot
from .processing import LEVELS
from .widgets import badge, label


TABS = {
    "overview": ("Overview", "Genel Bakış"),
    "noise": ("Noise Analysis", "Gürültü Analizi"),
    "performance": ("Filter Performance", "Filtre Performansı"),
    "optimization": ("Optimization", "Optimizasyon"),
    "classes": ("Class Analysis", "Sınıf Analizi"),
    "stats": ("Statistics", "İstatistik"),
    "edges": ("Edge Preservation", "Kenar Koruma"),
    "speed": ("Processing Time", "İşlem Süresi"),
}
NOISE_CHARTS = {
    "distribution": ("Gaussian distribution", "Gauss dağılımı"),
    "std": ("Target vs. actual σ", "Hedef ve gerçek σ"),
    "clip": ("Clipping effect", "Kırpma etkisi"),
    "density": ("Salt-and-pepper density", "Tuz ve biber yoğunluğu"),
    "mean_psnr_db": "PSNR (dB)", "mean_ssim": "SSIM",
}
STATS = {
    "tests": ("Friedman + Wilcoxon / Holm", "Friedman + Wilcoxon / Holm"),
    "correlation": ("Spearman correlation", "Spearman korelasyonu"),
    "loss": ("Negative improvement", "Negatif iyileşme"),
}
EDGE = {
    "mean_correlation": ("Gradient correlation", "Gradyan korelasyonu"),
    "mean_mae": ("Gradient MAE", "Gradyan MAE"),
    "edge_density": ("Edge density correlation", "Kenar yoğunluğu korelasyonu"),
}
SPEED = {"median_time_ms": TIME, "mean_psnr_db": "PSNR vs. ms", "mean_ssim": "SSIM vs. ms"}
QUALITY = {k: METRICS[k] for k in ("mean_psnr_db", "mean_ssim")}
PILOT = ("Pilot optimization", "Pilot optimizasyonu")
EVALUATION = ("Independent evaluation", "Bağımsız değerlendirme")
FEATURES = {"shannon_entropy": "entropy", "mean_intensity": "mean", "contrast": "contrast", "edge_density": "edges"}
TOP = ("Ranking", "Sıralama")


def significance(row, adjusted=False):
    key = "p_holm" if adjusted else "p_value"
    value = float(row[key])
    if value >= 1e-300:
        return f"{value:.3g}"
    log = float(row["log10_p_holm" if adjusted else "log10_p"])
    return f"{10 ** (log % 1):.2f}e{math.floor(log)}" if math.isfinite(log) else "<1e−300"


class Analytics(QWidget):
    def __init__(self, window):
        super().__init__()
        self.state, self.data, self.db = window.state, window.data, window.evidence
        self.histogram = None
        self.root = box(self, margin=16, gap=12)
        self.tabs = QTabBar()
        self.tabs.setExpanding(True)
        self.tabs.setElideMode(Qt.ElideNone)
        for key in TABS:
            self.tabs.addTab(key)
        self.root.addWidget(self.tabs)
        self.tools = QWidget()
        row = box(self.tools, True, gap=8)
        self.root.addWidget(self.tools)
        self.choices = {}
        def add(key, items, default=None, width=None, tip=None):
            combo = choose(self.state, items, default, width, tip)
            self.choices[key] = combo
            row.addWidget(combo)
            combo.currentIndexChanged.connect(self.redraw)

        add("kind", NOISES, width=155, tip="noise_type")
        self.level = choose(self.state, {})
        self.level.setFixedWidth(85)
        row.addWidget(self.level)
        self.level.currentIndexChanged.connect(self.redraw)
        self.last_kind = None
        add("noise_chart", NOISE_CHARTS, "std")
        add("metric", METRICS, tip="metric")
        add("quality", QUALITY, tip="metric")
        add("method", {"all_methods": ALL, **{k: k for k in METHODS}}, tip="filter")
        add("family", METHODS, tip="filter")
        add("mode", MODES, "balanced", tip="preset")
        add("class", self.data.classes, "airplane", tip="class")
        add("tests", STATS)
        add("edge_metric", EDGE)
        add("speed", SPEED)
        add("space", {i: (f"Sigma Space = {i}", f"Uzamsal Sigma = {i}") for i in (1, 3, 5, 10)}, 3)
        self.content = QWidget()
        self.root.addWidget(self.content, 1)
        split = box(self.content, True, gap=14)
        graph, col = card(margin=12)
        self.plot = Plot(self.state)
        col.addWidget(self.plot, 1)
        self.hint = caption(self.state, ("Scroll to zoom   ·   Double-click to reset", "Tekerlekle yakınlaştırın   ·   Sıfırlamak için çift tıklayın"), "muted")
        col.addWidget(self.hint, 0, Qt.AlignHCenter)
        split.addWidget(graph, 6)
        self.panel, right = card(margin=14, gap=10)
        split.addWidget(self.panel, 4)
        self.source = label("", "count")
        right.addWidget(self.source, 0, Qt.AlignLeft)
        self.heading = label("", "heading")
        self.heading.setWordWrap(True)
        right.addWidget(self.heading)
        self.table = Table(self.state)
        self.table.setMinimumWidth(315)
        self.table.setMinimumHeight(130)
        self.table.setMaximumHeight(249)
        right.addWidget(self.table, 1)
        self.note = label("", "secondary")
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.note)
        right.addStretch()
        self.overview = QWidget()
        self.root.addWidget(self.overview, 1)
        self.make_overview()
        self.tabs.currentChanged.connect(self.redraw)
        self.state.language_changed.connect(self.translate)
        self.translate()

    def make_overview(self):
        grid = QGridLayout(self.overview)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(13)
        counts = self.db.evaluation["counts"]
        self.parts = {key: sum(item.partition == key for item in self.data.inventory)
                      for key in ("evaluation", "pilot", "excluded")}
        levels = {(r["noise_type"], r["noise_level"]) for r in self.db.levels}
        stats = [
            ("images", "images", len(self.data.inventory)),
            ("evaluation_count", ("Unique Images", "Benzersiz Görüntüler"), len(self.data.inventory) - self.parts["excluded"]),
            ("explorer", ("Pilot Images", "Pilot Görüntüler"), self.parts["pilot"]),
            ("database", "evaluation_count", counts["images"]),
            ("classes", "classes", counts["classes"]),
            ("noise", ("Noise Types", "Gürültü Türleri"), len({k for k, _ in levels})),
            ("methods", ("Noise Levels", "Gürültü Düzeyleri"), len(levels)),
            ("denoising", "methods", len(self.data.methods)),
            ("analytics", ("Quality Measurements", "Kalite Ölçümleri"), counts["unique_quality"]),
        ]
        self.counts = {}
        for i, (symbol, name, count) in enumerate(stats):
            tile, col = card(margin=12, gap=5)
            col.addWidget(badge(symbol, ("#2DD4BF", "#60A5FA", "#B497FF", "#FB923C")[i % 4], 35))
            col.addStretch()
            col.addWidget(caption(self.state, name))
            value = label("", "number")
            self.counts[value] = count
            col.addWidget(value)
            grid.addWidget(tile, i // 3, i % 3)
        frame, right = card()
        self.partition = Plot(self.state)
        right.addWidget(self.partition, 1)
        self.partition_note = label("", "secondary")
        self.partition_note.setWordWrap(True)
        right.addWidget(self.partition_note)
        grid.addWidget(frame, 0, 3, 3, 1)
        for i in range(4):
            grid.setColumnStretch(i, 2 if i == 3 else 1)

    @property
    def tab(self):
        return list(TABS)[self.tabs.currentIndex()]

    def translate(self):
        for i, key in enumerate(TABS):
            self.tabs.setTabText(i, self.state.t(TABS[key]))
        for widget, count in self.counts.items():
            widget.setText(self.state.number(count))
        self.redraw()

    def show_evidence(self, condition, priority, category, best):
        kind, level = condition
        tab = "edges" if priority == "edge" else "classes" if category != "all" else "speed" if priority == "speed" else "performance"
        self.tabs.setCurrentIndex(list(TABS).index(tab))
        for key, value in {"kind": kind, "mode": best["mode"], "class": category, "family": best["filter_name"],
                           "quality": "mean_ssim" if priority == "ssim" else "mean_psnr_db",
                           "metric": "mean_ssim" if priority == "ssim" else "mean_psnr_db",
                           "method": "all_methods", "speed": "median_time_ms", "edge_metric": "mean_correlation"}.items():
            with QSignalBlocker(self.choices[key]):
                select(self.choices[key], value)
        self.redraw()
        select(self.level, level)
        self.redraw()

    def draw_overview(self):
        t = self.state.t
        plot = self.partition
        ax = plot.begin(("Dataset partitions", "Veri bölümleri"))
        ax.grid(False)
        values = list(self.parts.values())
        names = [t("evaluation"), t("pilot"), t(("Excluded duplicate", "Hariç tutulan kopya"))]
        plot.figure.subplots_adjust(left=.04, right=.96, top=.87, bottom=.26)
        wedges, _ = ax.pie(values, colors=["#14B8A6", "#B497FF", "#FB923C"], startangle=90,
                           wedgeprops={"width": .26})
        ax.text(0, 0, self.state.number(sum(values)), color=plot.fg, size=18, weight="bold", ha="center", va="center")
        labels = [f"{name}   {self.state.number(n)}" for name, n in zip(names, values)]
        ax.legend(wedges, labels, loc="upper center", bbox_to_anchor=(.5, -.02), fontsize=9, frameon=False, labelcolor=plot.fg)
        plot.finish()
        counts = self.db.evaluation["counts"]
        self.partition_note.setText(t(("Stage 8    ·    Unique quality measurements include noisy inputs.",
                                      "Aşama 8    ·    Tekil kalite ölçümlerine gürültülü girdiler dahildir.")) +
                                    "\n" + self.state.number(counts["timing_measurements"]) +
                                    t((" filter timing samples", " filtre süre ölçümü")))

    def redraw(self):
        tab = self.tab
        self.overview.setVisible(tab == "overview")
        self.content.setVisible(tab != "overview")
        self.tools.setVisible(tab != "overview")
        if tab == "overview":
            self.draw_overview()
            return
        self.v = {key: combo.currentData() for key, combo in self.choices.items()}
        self.kind = self.v["kind"]
        self.levels = LEVELS[self.kind]
        if self.kind != self.last_kind:
            self.last_kind = self.kind
            with QSignalBlocker(self.level):
                self.level.clear()
                for n in self.levels:
                    self.level.addItem(level_name(self.kind, n), float(n))
                self.level.setCurrentIndex(2)
        self.n = self.level.currentData()
        self.labels = [level_name(self.kind, n) for n in self.levels]
        self.index = self.level.currentIndex()
        fields = {
            "noise": ["noise_chart"], "performance": ["kind", "level", "method", "mode", "metric"],
            "optimization": ["kind", "level", "family", "quality"],
            "classes": ["kind", "level", "class", "family", "mode", "quality"],
            "stats": ["kind", "level", "tests", "quality"],
            "edges": ["kind", "edge_metric"], "speed": ["kind", "level", "mode", "speed"],
        }[tab]
        if tab == "optimization" and self.v["family"] == "bilateral":
            fields.append("space")
        if tab == "noise" and self.v["noise_chart"] in QUALITY:
            fields.append("kind")
        if tab == "edges" and self.v["edge_metric"] == "edge_density":
            fields.append("quality")
        for key, widget in {**self.choices, "level": self.level}.items():
            widget.setVisible(key in fields)
        self.plot.setMinimumHeight(390 if tab == "classes" else 240)
        self.hint.setToolTip(self.state.t(("Use the wheel over the plot to magnify a region.",
                                           "Bir alanı büyütmek için grafik üzerinde fare tekerleğini kullanın.")))
        getattr(self, "draw_" + tab)()

    def summary(self, title, headers, rows, note="", source=None, colors=None):
        self.source.setText(source or self.state.t(EVALUATION) + "   ·   n = " + self.state.number(self.db.analysis["images"]))
        self.heading.setText(self.state.t(title))
        self.table.fill(headers, rows, colors=colors)
        self.table.setMinimumHeight(42 + len(rows) * 32)
        self.table.setMaximumHeight(42 + len(rows) * 46)
        self.table.verticalHeader().setSectionResizeMode(self.table.verticalHeader().ResizeMode.Stretch)
        self.note.setText(self.state.t(note))
        self.note.setVisible(bool(note))

    def fmt(self, values, digits=4):
        return [self.state.number(float(v), digits) for v in values]

    def draw_noise(self):
        key = self.v["noise_chart"]
        if key in QUALITY:
            rows = [self.db.rows(self.kind, n, "noisy")[0] for n in self.levels]
            ys = [float(r[key]) for r in rows]
            self.plot.lines(QUALITY[key], self.labels, {"noisy": ys})
            self.summary("noisy_image", ["level", QUALITY[key]], list(zip(self.labels, self.fmt(ys))))
            return
        salt = key == "density"
        data = self.db.noise["salt_pepper" if salt else "gaussian"]
        labels = [level_name("salt_pepper" if salt else "gaussian", row["target_density" if salt else "target_sigma"]) for row in data]
        if key == "distribution":
            if self.histogram is None:
                self.histogram = imread(ROOT / "results/figures/noise/04_gaussian_noise_histograms.png")
            ax = self.plot.begin(NOISE_CHARTS[key])
            self.plot.figure.subplots_adjust(left=.01, right=.99, bottom=.02, top=.90)
            ax.imshow(self.histogram)
            ax.axis("off")
            self.plot.finish()
            series = {("Mean", "Ortalama"): "raw_mean", "σ": "raw_std"}
        elif salt:
            series = {("Target %", "Hedef %"): "target_density", ("Selected %", "Seçilen %"): "selection_ratio",
                      ("Changed %", "Değişen %"): "changed_ratio"}
        elif key == "clip":
            series = {("Low %", "Alt %"): "lower_clip_ratio", ("High %", "Üst %"): "upper_clip_ratio",
                      ("Total %", "Toplam %"): "clip_ratio"}
        else:
            series = {("Target", "Hedef"): "target_sigma", ("Raw σ", "Ham σ"): "raw_std",
                      ("Final σ", "Son σ"): "difference_std"}
        values = {k: [row[col] * (100 if key in ("clip", "density") else 1) for row in data] for k, col in series.items()}
        if key != "distribution":
            self.plot.lines(NOISE_CHARTS[key], labels, values)
        self.summary(NOISE_CHARTS[key], [("Level", "Düzey"), *series],
                     [[name, *self.fmt(nums)] for name, nums in zip(labels, zip(*values.values()))],
                     ("Raw noise precedes clipping. Final values include clipping and rounding.",
                      "Ham gürültü kırpma öncesindedir. Son değerler kırpma ve yuvarlamayı içerir.") if not salt else
                     ("Selected pixels may already be black or white.", "Seçilen pikseller zaten siyah veya beyaz olabilir."),
                     f"{self.state.t('pilot')}   ·   n = {data[0]['applications']}")

    def draw_performance(self):
        key, mode = self.v["metric"], self.v["mode"]
        methods = METHODS if self.v["method"] == "all_methods" else [self.v["method"]]
        data = [{r["filter_name"]: float(r[key]) for r in self.db.rows(self.kind, n, mode)} for n in self.levels]
        series = {m: [row[m] for row in data] for m in methods}
        self.plot.lines(METRICS[key], self.labels, series, self.index)
        self.ranking(key, self.db.rows(self.kind, self.n, mode))

    def ranking(self, key, records, note="", source=None):
        t = self.state.t
        rows = rank(records, key, key in ("mean_mse", "median_time_ms"))
        names = [r["filter_name"] for r in rows]
        title = t(TOP) + "    ·    " + level_name(self.kind, self.n)
        if not note:
            note = t(("Leading filter parameters", "Lider filtrenin parametreleri")) + "\n" + params_text(self.state, json.loads(rows[0]["filter_parameters"]))
            note += "\n\n" + t(("Mean quality gain over noisy input", "Gürültülü girdiye göre ortalama kazanç"))
            note += "\nΔPSNR   " + self.state.number(float(rows[0]["mean_delta_psnr_db"]), 3) + " dB"
            note += "     ΔSSIM   " + self.state.number(float(rows[0]["mean_delta_ssim"]), 4)
        self.summary(title, ["filter", METRICS.get(key, TIME), TIME if key != "median_time_ms" else "PSNR (dB)"],
                     [[t(r["filter_name"]), *self.fmt([r[key], r["median_time_ms" if key != "median_time_ms" else "mean_psnr_db"]])]
                      for r in rows], note, source, names)

    def draw_optimization(self):
        family, key = self.v["family"], self.v["quality"]
        grid = [r for r in matching(self.db.grid, self.kind, self.n) if r["filter_name"] == family]
        pilot = [r for r in matching(self.db.pilot, self.kind, self.n) if r["filter_name"] == family]
        if family == "median":
            self.plot.bars(QUALITY[key], [family] * len(grid), [float(r[key]) for r in grid], 4,
                           [f"{int(float(r['kernel_size']))} × {int(float(r['kernel_size']))}" for r in grid])
        else:
            params = ("kernel_size", "sigma_x") if family == "gaussian" else ("diameter", "sigma_color")
            subset = [r for r in grid if family == "gaussian" or float(r["sigma_space"]) == self.v["space"]]
            lookup = {(float(r[params[0]]), float(r[params[1]])): float(r[key]) for r in subset}
            xs, ys = (sorted({k[idx] for k in lookup}) for idx in (1, 0))
            subtitle = "σ X = σ Y" if family == "gaussian" else self.state.t("sigma_color")
            self.plot.heatmap(f"{QUALITY[key]}    ·    {self.state.t(params[0])} × {subtitle}",
                              [f"{x:g}" for x in xs], [f"{y:g}" for y in ys],
                              [[lookup[y, x] for x in xs] for y in ys], 3)
        rows = []
        notes = []
        for mode, title in MODES.items():
            initial = mode == "default"
            record = pilot[0] if initial else next(r for r in pilot if r["criterion"] == mode)
            prefix = "baseline_" if initial else "optimized_"
            params = json.loads(record[prefix + "parameters"])
            rows.append([self.state.t(title), *self.fmt([record[prefix + "psnr_db"], record[prefix + "ssim"]])])
            notes.append(self.state.t(title) + "   " + " / ".join(f"{v:g}" for v in params.values()))
        description = " / ".join(self.state.t(k) for k in params)
        counts = self.db.optimization["counts"]
        self.summary(self.state.t(("Tested combinations", "Denenen birleşimler")) + f"   {len(grid)} / {counts['parameters']}",
                     ["preset", "PSNR (dB)", "SSIM"], rows, "\n".join([description, *notes]),
                     f"{self.state.t(PILOT)}   ·   n = {counts['images']}")

    def draw_classes(self):
        t = self.state.t
        category, mode, key = self.v["class"], self.v["mode"], self.v["quality"]
        family = self.v["family"]
        lookup = {(r["class_name"], float(r["noise_level"])): float(r[key]) for r in self.db.classes
                  if r["filter_name"] == family and r["noise_type"] == self.kind
                  and r["selection_criterion"] == ("baseline" if mode == "default" else mode)}
        values = [[lookup[c, level] for level in self.levels] for c in self.data.classes]
        self.plot.heatmap(t(family) + "    ·    " + QUALITY[key], self.labels, [t(c) for c in self.data.classes],
                          values, 3 if key == "mean_ssim" else 2, self.data.classes.index(category))
        rows = self.db.rows(self.kind, self.n, mode, category)
        winners = [t(rank(rows, metric)[0]["filter_name"]) for metric in QUALITY]
        note = t(("Class leaders", "Sınıf liderleri")) + f"\nPSNR    {winners[0]}\nSSIM    {winners[1]}"
        self.ranking(key, rows, note, t(category) + "   ·   n = " + rows[0]["sample_count"])

    def draw_stats(self):
        t = self.state.t
        choice = self.v["tests"]
        key = "ssim" if self.v["quality"] == "mean_ssim" else "psnr_db"
        rows = matching(self.db.stats, self.kind, self.n)
        if choice == "correlation":
            corrs = matching(self.db.correlations, self.kind, self.n)
            values = [[float(next(r["spearman_rho"] for r in corrs if r["filter_name"] == method
                                  and r["feature"] == feat and r["metric"] == "delta_" + key)) for method in METHODS]
                      for feat in FEATURES]
            self.plot.heatmap("Spearman ρ    ·    Δ" + QUALITY[self.v["quality"]],
                              [t(m) for m in METHODS], [t(k) for k in FEATURES.values()], values, 3)
            self.summary("Spearman ρ", ["metric_name", *METHODS], [[t(k), *self.fmt(v, 3)] for k, v in zip(FEATURES.values(), values)],
                         ("Correlation describes association, not causation.", "Korelasyon ilişkiyi gösterir, nedenselliği kanıtlamaz."))
        elif choice == "loss":
            desc = [r for r in rows if r["record_type"] == "descriptive"]
            vals = [[100 * float(r[k + "_degradation_rate"]) for k in ("psnr", "ssim")] for r in desc]
            self.plot.bars(STATS[choice], [r["filter_name"] for r in desc], [v[int(key == "ssim")] for v in vals])
            self.summary(("Images with lower quality", "Kalitesi düşen görüntüler"), ["filter", "PSNR %", "SSIM %"],
                         [[t(r["filter_name"]), *self.fmt(v, 2)] for r, v in zip(desc, vals)],
                         ("Percentage below the noisy input.", "Gürültülü girdinin altında kalan görüntü yüzdesi."))
        else:
            tests = [r for r in rows if r["metric"] == key]
            test = next(r for r in tests if r["record_type"] == "friedman")
            pairs = [r for r in tests if r["record_type"] == "wilcoxon"]
            names = [t(r["filter_a"]) + " − " + t(r["filter_b"]) for r in pairs]
            title = t(("Mean paired difference", "Ortalama eşli fark")) + "    ·    " + QUALITY[self.v["quality"]]
            self.plot.bars(title, [r["filter_a"] for r in pairs], [float(r["mean_a_minus_b"]) for r in pairs],
                           4, names)
            note = f"Friedman χ² = {float(test['statistic']):.2f}    ·    p = {significance(test)}\nKendall W = {float(test['kendall_w']):.4f}    ·    α = {self.db.analysis['alpha']}\n"
            note += t(("Significant after Holm", "Holm sonrası anlamlı")) + f"   {sum(r['significant'] == 'True' for r in pairs)} / {len(pairs)}\n"
            note += t(("The chart shows mean differences. Kendall W measures effect size.",
                       "Grafik ortalama farkları gösterir. Kendall W etki büyüklüğünü ölçer."))
            self.summary("Wilcoxon   /   Holm", [("Pair", "Çift"), "p", "p (Holm)"],
                         [[name, significance(row), significance(row, True)] for name, row in zip(names, pairs)], note)

    def draw_edges(self):
        t = self.state.t
        metric = self.v["edge_metric"]
        rows = self.db.edges
        here = [r for r in rows if r["noise_type"] == self.kind]
        level = here[0]["noise_level"]
        if metric == "edge_density":
            key = "delta_ssim" if self.v["quality"] == "mean_ssim" else "delta_psnr_db"
            corr = [r for r in matching(self.db.correlations, self.kind, level) if r["metric"] == key and r["feature"] == "edge_density"]
            self.plot.bars("Spearman ρ   ·   Δ" + QUALITY[self.v["quality"]] + "   ·   n = " + corr[0]["sample_count"],
                           [r["filter_name"] for r in corr], [float(r["spearman_rho"]) for r in corr], 3)
            note = ("Density vs. quality gain uses the full evaluation. The Sobel table uses the subset.",
                    "Yoğunluk ve kalite kazancı ilişkisi tüm değerlendirmeye, Sobel tablosu alt örnekleme aittir.")
        else:
            names = [*METHODS, "noisy"]
            matrix = [[next(r[metric] for r in rows if r["noise_type"] == k and r["filter_name"] == m)
                       for k in NOISES] for m in names]
            self.plot.heatmap(EDGE[metric], [t(NOISES[k]) + " " + level_name(k, next(r["noise_level"] for r in rows if r["noise_type"] == k))
                                           for k in NOISES], [t(m) for m in names], matrix, 4)
            note = ("Higher gradient correlation and lower gradient MAE indicate better agreement with the original.",
                    "Yüksek gradyan korelasyonu ve düşük gradyan MAE, orijinalle daha iyi uyumu gösterir.")
        self.summary(t(NOISES[self.kind]) + "   " + level_name(self.kind, level), ["filter", "Pearson r", "MAE"],
                     [[t(r["filter_name"]), *self.fmt([r["mean_correlation"], r["mean_mae"]])] for r in here], note,
                     t(("Sobel subset", "Sobel alt örneklemi")) + f"   ·   n = {here[0]['images']}")

    def draw_speed(self):
        metric, mode = self.v["speed"], self.v["mode"]
        data = [{r["filter_name"]: r for r in self.db.rows(self.kind, n, mode)} for n in self.levels]
        series = {}
        for method in METHODS:
            times = [float(row[method]["median_time_ms"]) for row in data]
            series[method] = times if metric == "median_time_ms" else (times, [float(row[method][metric]) for row in data])
        self.plot.lines(SPEED[metric], self.labels, series, self.index if metric == "median_time_ms" else None,
                        metric != "median_time_ms", "" if metric == "median_time_ms" else self.state.t(TIME))
        self.ranking("median_time_ms", list(data[self.index].values()),
                     ("Recorded times depend on the measurement computer.", "Kayıtlı süreler ölçüm bilgisayarına bağlıdır."))
