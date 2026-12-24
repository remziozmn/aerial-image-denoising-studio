"""Süre istatistiklerini, ölçüm sınırlarını ve OpenCV ayarlarının korunmasını sınar."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src import experiments, filters


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/experiment_config.json").read_text(encoding="utf-8"))
SETTINGS = CONFIG["benchmark"]
PARAMS = CONFIG["filters"]


@pytest.fixture
def rgb():
    return np.random.default_rng(91).integers(0, 256, size=(50, 80, 3), dtype=np.uint8)


def opencv_state():
    return cv2.getNumThreads(), cv2.ocl.useOpenCL()


def test_benchmark_config():
    assert SETTINGS == {"warmup_runs": 3, "timing_repetitions": 5,
                        "opencv_threads": 1, "use_opencl": False}


def test_timing_boundaries_and_statistics(monkeypatch, rgb):
    # Denetimli sayaç yalnızca bu testte kullanılır.
    events = []
    durations = [1_500_000, 2_000_000, 500_000, 8_000_000, 3_000_000]
    ticks = iter(t for i, ns in enumerate(durations) for t in (i * 10**7, i * 10**7 + ns))
    outputs = []
    median = cv2.medianBlur
    validate = filters._validate

    def timer():
        events.append("tick")
        return next(ticks)

    def record_validation(*args, **kwargs):
        events.append("validate")
        validate(*args, **kwargs)

    def record_call(image, size):
        events.append("opencv")
        assert opencv_state() == (1, False)
        assert image is rgb
        outputs.append(median(image, size))
        return outputs[-1]

    monkeypatch.setattr(experiments, "time", SimpleNamespace(perf_counter_ns=timer))
    monkeypatch.setattr(filters, "_validate", record_validation)
    monkeypatch.setattr(cv2, "medianBlur", record_call)
    result, stats = experiments.benchmark_filter(rgb, "median", PARAMS["median"], SETTINGS)
    assert events == ["validate"] + ["opencv"] * 3 + ["tick", "opencv", "tick"] * 5
    assert result is outputs[3]
    assert [stats[f"time_run_{i}_ms"] for i in range(1, 6)] == [1.5, 2, 0.5, 8, 3]
    assert stats["time_mean_ms"] == 3
    assert stats["time_median_ms"] == 2
    assert stats["time_std_ms"] == pytest.approx((34.5 / 5) ** 0.5)
    assert stats["time_min_ms"] == 0.5 and stats["time_max_ms"] == 8
    assert stats["time_ms_per_megapixel"] == 500


@pytest.mark.parametrize("name", filters.FILTER_NAMES)
def test_real_benchmark_restores_state_and_input(name, rgb):
    initial = opencv_state()
    snapshot = rgb.copy()
    result, stats = experiments.benchmark_filter(rgb, name, PARAMS[name], SETTINGS)
    assert opencv_state() == initial
    np.testing.assert_array_equal(rgb, snapshot)
    np.testing.assert_array_equal(result, filters.apply_filter(rgb, name, PARAMS[name]))
    assert len(stats) == 11
    assert all(np.isfinite(t) and t >= 0 for t in stats.values())
    assert stats["time_min_ms"] <= stats["time_median_ms"] <= stats["time_max_ms"]


def test_changed_output_detected_and_state_restored(monkeypatch, rgb):
    initial = opencv_state()
    calls = []

    def inconsistent(image, size):
        calls.append(size)
        result = image.copy()
        if len(calls) == 8:
            result[0, 0, 0] ^= 1
        return result

    monkeypatch.setattr(cv2, "medianBlur", inconsistent)
    with pytest.raises(RuntimeError, match="aynı filtre çıktısını"):
        experiments.benchmark_filter(rgb, "median", PARAMS["median"], SETTINGS)
    assert len(calls) == 8 and opencv_state() == initial


@pytest.mark.parametrize("fail_at", [1, 4, 8])
def test_restore_on_opencv_exception(monkeypatch, rgb, fail_at):
    initial = opencv_state()
    calls = []

    def failing(image, size):
        assert opencv_state() == (1, False)
        calls.append(size)
        if len(calls) == fail_at:
            raise cv2.error("Deneme hatası")
        return image.copy()

    monkeypatch.setattr(cv2, "medianBlur", failing)
    with pytest.raises(cv2.error):
        experiments.benchmark_filter(rgb, "median", PARAMS["median"], SETTINGS)
    assert opencv_state() == initial


@pytest.mark.parametrize("field,value", [
    ("timing_repetitions", 0), ("warmup_runs", -1), ("opencv_threads", True), ("use_opencl", 0),
])
def test_bad_settings(rgb, field, value):
    initial = opencv_state()
    with pytest.raises(ValueError, match=field):
        experiments.benchmark_filter(rgb, "median", PARAMS["median"], {**SETTINGS, field: value})
    assert opencv_state() == initial


def test_five_image_workflow_on_temporary_data(tmp_path, monkeypatch):
    """Üretim verileri yerine beş küçük yapay dizide çağrı sayılarını ve eşleşmeyi denetler."""
    import hashlib

    import pandas as pd

    from src.metrics import calculate_quality_metrics
    from src.noise import generate_noisy_image, noise_seed

    rng = np.random.default_rng(11)
    samples, references, originals = [], {}, {}
    for name, filename in experiments.EXAMPLES.items():
        image = rng.integers(0, 256, size=(20, 29, 3), dtype=np.uint8)
        cv2.imencode(".png", image[:, :, ::-1])[1].tofile(tmp_path / filename)
        originals[name] = image
        samples.append({"image_id": name, "class_name": name, "filename": filename,
                        "relative_path": filename})
        for kind, level in experiments.VALIDATION_LEVELS.items():
            key = (name, kind, level)
            noisy = generate_noisy_image(image, *key, CONFIG)
            references[key] = (noise_seed(42, *key), hashlib.sha256(noisy.tobytes()).hexdigest())

    scores, calls, draws = [], [], []
    prepare = filters.prepare_filter

    def record_prepare(image, method, params):
        call = prepare(image, method, params)

        def record_call():
            output = call()
            calls.append((image, method, output))
            return output

        return record_call

    def record_score(reference, candidate, config):
        scores.append((reference, candidate))
        return calculate_quality_metrics(reference, candidate, config)

    def record_draw(*args, **kwargs):
        draws.append(generate_noisy_image(*args, **kwargs))
        return draws[-1]

    monkeypatch.setattr(experiments, "prepare_filter", record_prepare)
    monkeypatch.setattr(experiments, "calculate_quality_metrics", record_score)
    monkeypatch.setattr(experiments, "generate_noisy_image", record_draw)
    with experiments.benchmark_settings(SETTINGS):
        quality, timing, images, checks = experiments.run_quality_validation(
            tmp_path, CONFIG, pd.DataFrame(samples), references
        )
    assert len(draws) == 10 and len(scores) == 40 and len(calls) == 159
    assert all(source is draws[0] for source, _, _ in calls[:9])
    assert checks["warmups_by_filter"] == dict.fromkeys(filters.FILTER_NAMES, 3)
    assert len(images) == 4 and checks["psnr_opencv_matches"] == 40
    assert len(quality) == 40 and len(timing) == 30
    assert timing[timing.order_position == 1].method.tolist() == list(filters.FILTER_NAMES * 4)[:10]
    for index, source in enumerate(draws):
        group = calls[9+15*index:9+15*(index+1)]
        assert all(array is source for array, _, _ in group)
        assert scores[index][1] is source
        for position in range(3):
            row = timing.iloc[3*index + position]
            reference, candidate = scores[10 + 3*index + position]
            np.testing.assert_array_equal(reference, originals[row.image_id])
            assert candidate is group[position*5][2]
            assert row.method == group[position*5][1]
    summary = experiments.save_quality_results(tmp_path, CONFIG, quality, timing, checks)
    assert summary["counts"]["timing_measurements"] == 150
    assert summary["counts"]["warmup_calls"] == 9
    assert summary["validation"]["passed"] and not summary["errors"]
    assert json.loads((tmp_path / "quality_summary.json").read_text()) == summary
    saved = pd.read_csv(tmp_path / "quality_metrics_validation.csv", dtype={"seed": str})
    assert saved.shape == (40, 20)
    baseline = saved[saved.method == "noisy"]
    assert baseline[["time_median_ms", "time_ms_per_megapixel"]].isna().all().all()
    assert baseline[list(experiments.IMPROVEMENTS)].eq(0).all().all()
    for row in saved.itertuples():
        assert int(row.seed) == references[row.image_id, row.noise_type, row.noise_level][0]
    for record in summary["by_noise_and_method"]:
        entries = quality[(quality.noise_type == record["noise_type"])
                          & (quality.method == record["method"])]
        assert record["mean_psnr_db"] == pytest.approx(entries.psnr_db.mean())
    with pytest.raises(ValueError):
        experiments.save_quality_results(tmp_path, CONFIG, quality.iloc[:-1], timing, checks)
