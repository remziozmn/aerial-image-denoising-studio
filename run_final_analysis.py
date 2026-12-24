"""Aşama 8 tablolarını analiz eder, yalnızca kenar alt örneklemini yeniden işler."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import analysis, visualization
from src.experiments import write_json


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/evaluation/independent_evaluation_v1"
TARGET = ROOT / "results/final_analysis"


def read_inputs():
    metrics = SOURCE / "metrics"
    config = SOURCE / "config"
    samples = pd.read_csv(config / "evaluation_samples_snapshot.csv")
    settings = json.loads((config / "experiment_config_snapshot.json").read_text(encoding="utf-8"))
    frozen = json.loads((config / "optimized_parameters_snapshot.json").read_text(encoding="utf-8"))
    fields = ["image_id", "noise_type", "noise_level", "seed", "noisy_sha256", "parameter_id",
              "filter_name", "selection_criterion", "psnr_db", "ssim", "delta_psnr_db", "delta_ssim"]
    quality = pd.read_csv(metrics / "evaluation_quality_metrics.csv", usecols=fields, dtype={"seed": str})
    quality = quality[quality.selection_criterion.isin(["balanced", "noisy"])]
    if (len(samples) != 1994 or not samples.image_id.is_unique or len(quality) != 79760
            or set(samples.image_id) != set(quality.image_id)):
        raise ValueError("Bağımsız örneklem doğrulanamadı.")

    def balanced(name):
        table = pd.read_csv(metrics / f"evaluation_{name}_summary.csv")
        return table[table.selection_criterion == "balanced"]

    return samples, settings, frozen, quality, balanced("noise_level"), balanced("class")


def validate(tests, shares, classes, correlations, edges):
    """Yeni analizlerin kapsamını ve matematiksel sınırlarını denetler."""
    stats = tests[tests.record_type == "descriptive"]
    friedman = tests[tests.record_type == "friedman"]
    pairs = tests[tests.record_type == "wilcoxon"]
    assert len(stats) == 30 and len(shares) == len(friedman) == 20
    assert len(pairs) == 3 * friedman.significant.sum()
    assert friedman.kendall_w.between(0, 1).all()
    assert (pairs.p_holm >= pairs.p_value).all() and pairs.p_holm.le(1).all()
    assert all(np.isclose(sum(x[k] for k in ("noisy", "gaussian", "median", "bilateral")), 1)
               for x in shares)
    for metric in ("psnr_db", "ssim"):
        assert stats[metric+"_ci95_low"].le(stats["mean_"+metric]).all()
        assert stats[metric+"_ci95_high"].ge(stats["mean_"+metric]).all()
    assert len(correlations) == 240 and correlations.spearman_rho.between(-1, 1).all()
    assert correlations.sample_count.eq(1994).all()
    ranks = classes.groupby(["class_name", *analysis.LEVEL_KEYS])[["psnr_rank", "ssim_rank"]].sum()
    assert ranks.eq(6).to_numpy().all()
    assert len(edges) == 1680 and edges.image_id.nunique() == 210
    assert edges.groupby(["image_id", *analysis.LEVEL_KEYS]).filter_name.nunique().eq(4).all()
    assert edges.gradient_pearson.dropna().between(-1, 1).all() and edges.gradient_mae.ge(0).all()


def main():
    samples, settings, frozen, quality, levels, classes = read_inputs()
    features = pd.read_csv(ROOT / "results/metrics/image_statistics.csv")
    tests, shares = analysis.paired_statistics(levels, quality)
    performance = analysis.class_performance(classes)
    correlations = analysis.feature_correlations(quality, features)
    edges, examples = analysis.edge_preservation(ROOT, samples, quality, settings, frozen)
    validate(tests, shares, performance, correlations, edges)
    figures = TARGET / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for name, data in [("statistical_tests", tests), ("class_performance", performance),
                       ("feature_correlations", correlations), ("edge_preservation", edges)]:
        data.to_csv(TARGET / f"{name}.csv", index=False)
    edge_summary = edges.groupby([*analysis.LEVEL_KEYS, "filter_name"], as_index=False).agg(
        images=("image_id", "nunique"), defined_correlations=("gradient_pearson", "count"),
        mean_correlation=("gradient_pearson", "mean"), mean_mae=("gradient_mae", "mean"))
    paths = visualization.final_figures(figures, performance, correlations, edge_summary,
                                        examples, shares, levels)
    assert len(set(paths)) == 10
    for path in paths:
        with Image.open(path) as image:
            assert image.format == "PNG" and all(abs(v-300) < 0.01 for v in image.info["dpi"])
            image.verify()
    summary = {
        "evaluation_id": SOURCE.name, "images": len(samples), "selection": "balanced",
        "alpha": 0.05, "confidence_interval": "95% Student t for each mean",
        "holm_family": "three filter pairs within one metric and noise condition",
        "significant_friedman": int(tests[tests.record_type == "friedman"].significant.sum()),
        "significant_wilcoxon_holm": int(tests[tests.record_type == "wilcoxon"].significant.sum()),
        "win_shares": shares, "edge_sample": {"per_class": 10, "images": int(edges.image_id.nunique()),
        "base_seed": settings["random_seed"], "repetition_index": 0,
        "sampling": "lowest noise_seed(42, image_id, edge_sample, 0) per class"},
        "edge_summary": edge_summary.to_dict("records"),
        "examples": {name: examples[name, "gaussian"][0] for name in ("harbor", "forest")},
        "figures": [p.name for p in paths],
    }
    write_json(TARGET / "final_analysis_summary.json", summary)
    print("Verified", len(tests), "statistical rows,", len(performance), "class rows,",
          len(correlations), "correlations,", len(edges), "edge rows and", len(paths), "figures.")


if __name__ == "__main__":
    main()
