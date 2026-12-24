"""Aşama 2 veri kontrollerini, analizleri ve raporlamayı sırayla çalıştırır."""

import json
from pathlib import Path
from time import perf_counter

from src import analysis, dataset, visualization


ROOT = Path(__file__).resolve().parent


def run(root: Path) -> None:
    config = json.loads((root / "config/experiment_config.json").read_text(encoding="utf-8"))
    seed = config["random_seed"]
    results = root / config["results_path"]
    directory = dataset.find_dataset_dir(root / config["dataset_path"])
    print(f"Dataset: {directory}")

    inventory, duplicates = dataset.build_inventory(directory, root)
    summary = dataset.validate_dataset(inventory)
    summary["duplicate_groups"] = duplicates
    summary["duplicate_copies"] = sum(len(group) - 1 for group in duplicates)
    if not summary["matches_expected_counts"]:
        print("Uyarı: Sınıf sayıları beklenen 21 × 100 dağılımından farklı.")
    print(f"Unreadable files: {len(summary['unreadable_files'])}")
    print(f"Duplicate copies: {summary['duplicate_copies']}")
    print(f"Dimensions (width x height): {summary['dimensions']}")

    stats, counts = analysis.analyze_images(inventory, root)
    classes = analysis.class_statistics(inventory, stats)
    summary.update(analysis.overall_statistics(stats, counts))

    print("Saving dataset figures...", flush=True)
    visualization.create_figures(
        inventory, stats, counts, root, results / "figures/dataset", seed
    )
    pilot = dataset.select_samples(inventory, per_class=5, seed=seed)
    pilot, evaluation, excluded = dataset.experiment_splits(inventory, pilot, duplicates)
    summary["pilot"] = {"seed": seed, "per_class": 5, "total": len(pilot)}
    analysis.save_tables(results, root / "data/samples", inventory, stats, classes, summary, pilot)
    dataset.save_partitions(root / "data/samples", evaluation, excluded)

    print(classes.to_string(index=False, float_format="{:.4f}".format))
    print(f"Images: {len(inventory)} | Readable: {len(stats)} | Classes: {len(classes)}")
    print(f"Mean intensity: {stats.mean_intensity.mean():.4f}")
    print(f"Mean contrast: {stats.std_intensity.mean():.4f}")
    print(f"Pilot images: {len(pilot)} | Seed: {seed}")
    print(f"Results: {results}")


def main() -> int:
    start = perf_counter()
    try:
        run(ROOT)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Analiz tamamlanamadı. {exc}")
        return 1
    print(f"Analysis time: {perf_counter() - start:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
