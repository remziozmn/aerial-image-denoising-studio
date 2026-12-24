"""Aşama 3 deney listelerini kontrol eder ve pilot gürültü doğrulamasını başlatır."""

import json
from pathlib import Path
from time import perf_counter

from src import dataset, experiments, visualization


ROOT = Path(__file__).resolve().parent


def run(root: Path, repetition_index=0) -> dict:
    start = perf_counter()
    config = json.loads((root / "config/experiment_config.json").read_text(encoding="utf-8"))
    results = root / config["results_path"]
    levels = experiments.noise_levels(config)
    pilot, split = dataset.verified_pilot(root, config)
    print(f"Pilot: {len(pilot)} | Evaluation: {split['evaluation']} | Excluded: {split['excluded']}")
    examples = experiments.select_examples(pilot)
    tables, histograms, images = experiments.run_pilot(
        root, pilot, config, examples, repetition_index
    )
    summary = experiments.summarize_noise(tables, histograms)
    summary.update({
        "base_seed": config["random_seed"], "repetition_index": repetition_index,
        "levels": levels, "salt_ratio": config["noise"]["salt_pepper"]["salt_ratio"],
        "split": split, "figures": visualization.figure_inputs(examples, pilot, levels),
    })
    experiments.save_noise_results(results / "metrics", tables, summary)
    print("Saving eight figures...", flush=True)
    visualization.create_noise_figures(images, histograms, summary, results / "figures/noise")
    for item in summary["gaussian"]:
        print(f"σ={item['target_sigma']:g} | Raw SD {item['raw_std']:.5f} | "
              f"Final SD {item['difference_std']:.5f} | Clipped {item['clip_ratio']:.4%}")
    for item in summary["salt_pepper"]:
        print(f"Density {item['target_density']:.0%} | Selected {item['selection_ratio']:.6%} "
              f"| Changed {item['changed_ratio']:.6%}")
    print(f"Applications: {summary['total_applications']} | Passed: {summary['validation_passed']}")
    print(f"Analysis time: {perf_counter() - start:.3f} s")
    return summary


if __name__ == "__main__":
    try:
        report = run(ROOT)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Gürültü analizi tamamlanamadı. {exc}") from exc
    raise SystemExit(0 if report["validation_passed"] else 1)
