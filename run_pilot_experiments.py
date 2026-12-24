"""Aşama 6 pilotunu tek süreçte çalıştırır, denetler ve raporlar."""

import json
from pathlib import Path
from time import perf_counter

import cv2

from run_metrics_validation import save_environment
from src import analysis, experiments, visualization
from src.experiments import BASELINE_ID, write_json
from src.metrics import SSIM_CONSTANTS


ROOT = Path(__file__).resolve().parent


def save_csv(metrics, name, table):
    """Yalnızca bitmiş tabloyu yayımlar. Önceki koşunun satırlarına ekleme yapmaz."""
    temporary = metrics / f"{name}.tmp"
    table.to_csv(temporary, index=False)
    temporary.replace(metrics / f"{name}.csv")


def summarize_pilot(output, quality, counts, checks, cross):
    """Özetlerin ve şekillerin tamamı doğrulanmış kalite tablosundan üretilir."""
    metrics = output / "metrics"
    tables = analysis.pilot_tables(quality)
    expected = {"pilot_noise_level_summary": 40, "pilot_class_summary": 840,
                "pilot_filter_summary": 6, "pilot_best_methods": 1060}
    for name, size in expected.items():
        if len(tables[name]) != size:
            raise ValueError(f"Özet satır sayısı geçersiz: {name}")
    for name, table in tables.items():
        save_csv(metrics, name, table)
    best = tables["pilot_best_methods"]
    summary = {
        "baseline_id": BASELINE_ID, "scope": "105 pilot images only",
        "counts": counts, "checks": checks, "cross_validation_stage5": cross["passed"],
        "change_tolerance": analysis.CHANGE_TOLERANCE, "between_image_ddof": 1,
        "within_timing_group_ddof": 0,
        "rows": {name: len(table) for name, table in tables.items()},
        "observations": analysis.pilot_observations(quality, best),
        "median_time_ms_by_filter": quality[quality.method != "noisy"].groupby(
            "method").time_median_ms.median().to_dict(),
        "errors": [],
    }
    summary["figures"] = visualization.create_pilot_figures(quality, tables, output / "figures")
    if len(summary["figures"]) != 15:
        raise ValueError("Pilot grafikleri eksik.")
    fields = ["noise_type", "noise_level", "method", "mean_psnr_db", "mean_ssim", "median_time_ms"]
    print(tables["pilot_noise_level_summary"][fields].to_string(
        index=False, float_format=lambda v: f"{v:.6f}", na_rep="—"))
    return summary


def run(root: Path):
    start = perf_counter()
    config = json.loads((root / "config/experiment_config.json").read_text(encoding="utf-8"))
    pilot, references = experiments.load_pilot_baseline(root, config)
    results = root / config["results_path"]
    output = results / "pilot" / BASELINE_ID
    metrics = output / "metrics"
    checkpoints = output / "checkpoints"
    for directory in (metrics, output / "config", output / "figures"):
        directory.mkdir(parents=True, exist_ok=True)
    status = metrics / "pilot_summary.json"
    write_json(status, {"baseline_id": BASELINE_ID, "status": "incomplete"})
    snapshot = {**config, "baseline_id": BASELINE_ID, "repetition_index": 0,
                "ssim_constants": SSIM_CONSTANTS}
    write_json(output / "config/experiment_config_snapshot.json", snapshot)
    with experiments.benchmark_settings(config["benchmark"]):
        save_environment(metrics, config["benchmark"])
    print(f"{BASELINE_ID} | {len(pilot)} images | {len(references)} noise conditions", flush=True)
    quality, timing, checks = experiments.run_pilot_experiments(
        root, config, pilot, references, checkpoints)
    counts = experiments.validate_pilot_results(quality, timing, pilot, config, references)
    counts["warmup_calls"] = sum(checks["warmups_by_filter"].values())
    if counts["warmup_calls"] != 9:
        raise ValueError("Isınma çağrılarının sayısı uyuşmuyor.")
    save_csv(metrics, "pilot_quality_metrics", quality)
    save_csv(metrics, "pilot_timing", timing)
    cross = experiments.cross_validate_stage5(quality, results / "metrics/quality_metrics_validation.csv")
    write_json(metrics / "cross_validation_stage5.json", cross)
    if not cross["passed"]:
        raise ValueError("Aşama 5 karşılaştırması başarısız. cross_validation_stage5.json dosyasına bakın.")
    print(f"Stage 5 matches: {cross['matched_rows']} | Rendering pilot figures", flush=True)
    summary = summarize_pilot(output, quality, counts, checks, cross)
    for image_id in pilot.image_id:
        (checkpoints / f"{image_id}.json").unlink()
    if not any(checkpoints.iterdir()):
        checkpoints.rmdir()
    summary["total_seconds"] = perf_counter() - start
    summary["status"] = "complete"
    write_json(status, summary)
    print(f"Complete | Quality: {len(quality)} | Timing groups: {len(timing)} | "
          f"Raw times: {counts['timing_measurements']} | Total: {summary['total_seconds']:.3f}s")
    return summary


if __name__ == "__main__":
    try:
        run(ROOT)
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        raise SystemExit(f"Pilot deney tamamlanamadı. {exc}") from exc
