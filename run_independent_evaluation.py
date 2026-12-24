"""Aşama 8 bağımsız değerlendirmesini, seri ölçümü ve raporlamayı başlatır."""

import multiprocessing
from pathlib import Path
from time import perf_counter

from src.evaluation import completed_result, preflight, run_quality, verify_snapshots
from src.experiments import write_json


def run(root):
    start = perf_counter()
    study = preflight(root)
    previous = completed_result(study)
    if previous:
        print("Verified existing evaluation. No measurements repeated.", previous["counts"])
        return previous
    write_json(study.output / "metrics/evaluation_summary.json", {"status": "incomplete"})
    quality = run_quality(study)
    # Ölçüm kodunu işçi havuzu kapandıktan sonra yükle.
    verify_snapshots(study)
    from src.evaluation_benchmark import run_benchmark

    benchmark = run_benchmark(study)
    from src.evaluation_report import finish_evaluation

    return finish_evaluation(study, quality, benchmark, start)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run(Path(__file__).resolve().parent)
