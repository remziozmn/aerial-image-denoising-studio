"""Aşama 5 için beş pilot görüntüde kalite ve filtreleme süresini doğrular."""

import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import skimage

from src import experiments, visualization


ROOT = Path(__file__).resolve().parent


def hardware_info():
    """Windows'ta yalnızca işlemci ve bellek alanlarını okur, eksikleri boş bırakır."""
    info = {"cpu_model": platform.processor() or None, "logical_cpu_count": os.cpu_count(),
            "physical_core_count": None, "ram_capacity_bytes": None}
    if platform.system() == "Windows":
        query = """
        [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
        $cpu = Get-CimInstance -ClassName Win32_Processor
        $memory = Get-CimInstance -ClassName Win32_PhysicalMemory
        [PSCustomObject]@{
            cpu_model = ($cpu.Name -join ', ').Trim()
            physical_core_count = ($cpu | Measure-Object -Property NumberOfCores -Sum).Sum
            ram_capacity_bytes = ($memory | Measure-Object -Property Capacity -Sum).Sum
        } | ConvertTo-Json -Compress
        """
        try:
            output = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
                capture_output=True, encoding="utf-8", timeout=15, check=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            details = json.loads(output.stdout)
            for field in ("physical_core_count", "ram_capacity_bytes", "cpu_model"):
                if details.get(field):
                    info[field] = details[field] if field == "cpu_model" else int(details[field])
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return info


def save_environment(metrics, benchmark):
    """Yalnızca deneyle ilgili bilgileri ve etkin OpenCV ayarlarını kaydeder."""
    info = {
        "operating_system": f"{platform.system()} {platform.release()} ({platform.version()})",
        "architecture": platform.machine(), "python_version": platform.python_version(),
        **hardware_info(), "numpy_version": np.__version__, "opencv_version": cv2.__version__,
        "scikit_image_version": skimage.__version__, "opencv_threads": cv2.getNumThreads(),
        "use_opencl": cv2.ocl.useOpenCL(), "warmup_runs": benchmark["warmup_runs"],
        "timing_repetitions": benchmark["timing_repetitions"], "timer": "time.perf_counter_ns()",
        "execution_date": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "benchmark_environment.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def print_results(summary):
    """Tablodaki ortalamalar aynı beş özgün görüntüden elde edilir."""
    fields = ["noise_type", "method", "mean_mse", "mean_psnr_db", "mean_ssim",
              "mean_delta_psnr_db", "mean_delta_ssim", "median_time_ms"]
    table = pd.DataFrame(summary["by_noise_and_method"])[fields]
    print("\nStage 5 | Five-image validation only")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.5f}", na_rep="—"))
    print("\nMedian of condition medians (ms)")
    print(pd.Series(summary["median_time_ms_by_filter"]).to_string(float_format="{:.6f}".format))
    print("\nCounts")
    print(pd.Series(summary["counts"]).to_string())


def run(root: Path) -> dict:
    config = json.loads((root / "config/experiment_config.json").read_text(encoding="utf-8"))
    results = root / config["results_path"]
    metrics = results / "metrics"
    with experiments.benchmark_settings(config["benchmark"]):
        save_environment(metrics, config["benchmark"])
        samples, references = experiments.load_validation_samples(root, config)
        quality, timing, examples, checks = experiments.run_quality_validation(
            root, config, samples, references
        )
    summary = experiments.save_quality_results(metrics, config, quality, timing, checks)
    visualization.create_metric_figures(quality, examples, summary, results / "figures/metrics")
    print_results(summary)
    return summary


if __name__ == "__main__":
    try:
        run(ROOT)
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        raise SystemExit(f"Kalite ve süre doğrulaması tamamlanamadı. {exc}") from exc
