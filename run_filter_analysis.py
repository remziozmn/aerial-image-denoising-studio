"""Aşama 4 pilot filtrelerini çalıştırır ve çıktı doğrulamasını raporlar."""

import json
from pathlib import Path
from time import perf_counter

import cv2

from src import experiments, visualization


ROOT = Path(__file__).resolve().parent


def run(root: Path) -> dict:
    start = perf_counter()
    config = json.loads((root / "config/experiment_config.json").read_text(encoding="utf-8"))
    results = root / config["results_path"]
    pilot, info, references = experiments.load_filter_pilot(root, config)
    plan = visualization.filter_figure_plan(info, experiments.noise_levels(config))
    needed = visualization.filter_example_keys(plan)
    print(f"OpenCV {cv2.__version__} | Pilot: {len(pilot)} | Conditions: {len(references)}")
    table, images = experiments.run_filter_pilot(root, pilot, config, references, needed)
    summary = experiments.save_filter_results(results / "metrics", table, config, plan)
    if not summary["failed_validations"]:
        visualization.create_filter_figures(
            images, plan, config["filters"], results / "figures/filters"
        )
    print(f"Noise inputs matching Stage 3: {summary['matched_stage3_inputs']}")
    print(f"By filter: {summary['by_filter']} | By noise: {summary['by_noise_type']}")
    print(f"Passed: {summary['successful_validations']} | Failed: {summary['failed_validations']}")
    print(f"Stage 4 analysis time: {perf_counter() - start:.3f} s")
    return summary


if __name__ == "__main__":
    try:
        report = run(ROOT)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        raise SystemExit(f"Filtre analizi tamamlanamadı. {exc}") from exc
    raise SystemExit(1 if report["failed_validations"] else 0)
