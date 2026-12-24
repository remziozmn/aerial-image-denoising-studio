"""Kayıtlı özetleri koşula göre eşler. Yeni ölçüm veya istatistik testi üretmez."""

import json
from functools import cached_property

from .data import ROOT, EVALUATION, METRICS, read_rows
from .processing import PRESETS


FINAL = ROOT / "results" / "final_analysis"
OPT = ROOT / "results" / "optimization" / "grid_search_v1" / "metrics"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def matching(rows, kind, level):
    return [row for row in rows if row["noise_type"] == kind and float(row["noise_level"]) == level]


def rank(rows, metric, low=False):
    return sorted(rows, key=lambda row: float(row[metric]), reverse=not low)


class Evidence:
    def __init__(self):
        self.evaluation = load(EVALUATION / "evaluation_summary.json")
        self.optimization = load(OPT / "optimization_summary.json")
        self.analysis = load(FINAL / "final_analysis_summary.json")
        self.noise = load(METRICS / "noise_summary.json")
        self.levels = list(read_rows(EVALUATION / "evaluation_noise_level_summary.csv"))
        self.stats = list(read_rows(FINAL / "statistical_tests.csv"))
        self.correlations = list(read_rows(FINAL / "feature_correlations.csv"))
        self.edges = self.analysis["edge_summary"]

    @cached_property
    def classes(self):
        return list(read_rows(EVALUATION / "evaluation_class_summary.csv"))

    @cached_property
    def pilot(self):
        return list(read_rows(OPT / "baseline_vs_optimized.csv"))

    @cached_property
    def grid(self):
        return list(read_rows(OPT / "optimization_parameter_summary.csv"))

    def rows(self, kind, level, mode="balanced", category="all"):
        source = self.levels if category == "all" else self.classes
        criterion = "baseline" if mode == "default" else mode
        return [r for r in matching(source, kind, level)
                if (category == "all" or r["class_name"] == category)
                and r["selection_criterion"] == criterion]

    def recommend(self, kind, level, priority, category="all"):
        """En hızlı modda her yöntem için ölçülmüş dört ayarın en hızlısını seçer."""
        if (kind, level) not in PRESETS:
            return []
        mode = priority if priority in ("psnr", "ssim") else "balanced"
        rows = self.rows(kind, level, mode, category)
        if len(rows) != 3:
            return []
        if priority == "speed":
            candidates = [r for key in ("default", "balanced", "ssim", "psnr")
                          for r in self.rows(kind, level, key, category)]
            rows = [rank([r for r in candidates if r["filter_name"] == x["filter_name"]],
                         "median_time_ms", True)[0] for x in rows]
        prepared = []
        for row in rows:
            name = row["filter_name"]
            role = row["selection_criterion"]
            params = json.loads(row["filter_parameters"])
            if role != "baseline" and params != PRESETS[kind, level][name][role]["parameters"]:
                raise ValueError(row["parameter_id"])
            prepared.append(dict(row, params=params, mode="default" if role == "baseline" else role))
        if priority == "edge":
            edges = {r["filter_name"]: r for r in matching(self.edges, kind, level)}
            if category != "all" or any(row["filter_name"] not in edges for row in prepared):
                return []
            for row in prepared:
                row["edge"] = edges[row["filter_name"]]["mean_correlation"]
            return rank(prepared, "edge")
        if priority == "speed":
            return rank(prepared, "median_time_ms", True)
        if priority in ("psnr", "ssim"):
            return rank(prepared, "mean_psnr_db" if priority == "psnr" else "mean_ssim")
        for row in prepared:
            row["score"] = 1 + sum(float(r[key]) > float(row[key]) for key in ("mean_psnr_db", "mean_ssim")
                                   for r in prepared) / 2
        return sorted(prepared, key=lambda r: (r["score"], -float(r["mean_psnr_db"]),
                                                -float(r["mean_ssim"]), float(r["median_time_ms"])))
