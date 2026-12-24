"""Aşama 7 kalite taramasını ve ardından seri süre ölçümünü çalıştırır."""

import multiprocessing
from pathlib import Path
from time import perf_counter

from src import optimization as opt
from src.experiments import write_json


ROOT = Path(__file__).resolve().parent


def run(root):
    start = perf_counter()
    config, search, pilot, references, baseline = opt.preflight(root)
    grid = opt.parameter_grid(search, config["filters"])
    output = root / config["results_path"] / "optimization" / search["optimization_id"]
    for name in ("config", "metrics", "figures", "checkpoints"):
        (output / name).mkdir(parents=True, exist_ok=True)
    write_json(output / "config/experiment_config_snapshot.json", config)
    write_json(output / "config/optimization_config_snapshot.json", search)
    write_json(output / "metrics/optimization_summary.json", {"status": "incomplete"})
    grid.to_csv(output / "metrics/parameter_grid.csv", index=False)
    print(f"Pilot {len(pilot)} | Grid {len(grid)} | Workers {search['workers']}", flush=True)
    progress = opt.run_search(root, output, config, search, pilot, grid, references)
    # Raporlama araçlarını süreç havuzu kapandıktan sonra yükle.
    from src.optimization_report import finish_optimization

    return finish_optimization(root, output, config, search, pilot, grid, references,
                               baseline, progress, start)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run(ROOT)
