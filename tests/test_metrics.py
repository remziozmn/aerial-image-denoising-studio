"""RGB kalite ölçümlerini analitik örneklerle ve bağımsız çağrılarla sınar."""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.metrics import structural_similarity

from src.metrics import (
    calculate_mse, calculate_psnr, calculate_quality_improvement,
    calculate_quality_metrics, calculate_ssim,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/experiment_config.json").read_text(encoding="utf-8"))["metrics"]


def constant(value):
    return np.full((17, 23, 3), value, dtype=np.uint8)


def test_metric_settings():
    assert CONFIG == {
        "data_range": 255,
        "ssim": {"channel_axis": -1, "gaussian_weights": True, "sigma": 1.5,
                 "win_size": 11, "use_sample_covariance": False},
    }


def test_identical_images():
    reference = constant([12, 45, 91])
    with np.errstate(all="raise"):
        scores = calculate_quality_metrics(reference, reference.copy(), CONFIG)
    assert scores == {"mse": 0.0, "psnr_db": math.inf, "ssim": 1.0}
    assert all(type(x) is float for x in scores.values())


def test_black_and_white():
    scores = calculate_quality_metrics(constant(0), constant(255), CONFIG)
    assert scores["mse"] == 65025
    assert scores["psnr_db"] == pytest.approx(0, abs=1e-12)
    c1 = (0.01 * 255) ** 2
    assert scores["ssim"] == pytest.approx(c1 / (255**2 + c1), abs=1e-12)


def test_constant_difference():
    scores = calculate_quality_metrics(constant(100), constant(110), CONFIG)
    assert scores["mse"] == 100
    assert scores["psnr_db"] == pytest.approx(28.1308036, abs=1e-7)


@pytest.mark.parametrize("channel", range(3))
def test_one_channel_contributes_one_third(channel):
    reference = constant(100)
    candidate = reference.copy()
    candidate[:, :, channel] = 110
    assert calculate_mse(reference, candidate) == pytest.approx(100 / 3)
    assert calculate_psnr(reference, candidate) == pytest.approx(10 * math.log10(65025 * 3 / 100))


def test_negative_improvement():
    noisy = calculate_quality_metrics(constant(100), constant(110), CONFIG)
    filtered = calculate_quality_metrics(constant(100), constant(120), CONFIG)
    change = calculate_quality_improvement(noisy, filtered)
    assert change["delta_psnr_db"] == pytest.approx(-6.020599913)
    assert change["delta_ssim"] == pytest.approx(filtered["ssim"] - noisy["ssim"])
    assert change["delta_ssim"] < 0
    assert change["mse_reduction"] == -300
    assert change["mse_reduction_percent"] == -300


def test_zero_error_and_undefined_changes():
    perfect = calculate_quality_metrics(constant(0), constant(0), CONFIG)
    imperfect = calculate_quality_metrics(constant(0), constant(1), CONFIG)
    same = calculate_quality_improvement(perfect, perfect)
    assert same["delta_psnr_db"] is None and same["mse_reduction_percent"] is None
    worse = calculate_quality_improvement(perfect, imperfect)
    assert worse["delta_psnr_db"] == -math.inf and worse["mse_reduction_percent"] is None
    better = calculate_quality_improvement(imperfect, perfect)
    assert better["delta_psnr_db"] == math.inf and better["mse_reduction_percent"] == 100


def test_uint8_subtraction_is_safe_in_both_directions():
    a, b = constant([0, 255, 2]), constant([255, 0, 254])
    expected = (2 * 255**2 + 252**2) / 3
    assert calculate_mse(a, b) == calculate_mse(b, a) == pytest.approx(expected)


def test_rgb_ssim_and_unchanged_inputs():
    reference = np.random.default_rng(345).integers(256, size=(37, 21, 3), dtype=np.uint8)
    candidate = reference.copy()
    candidate[:, :, 0] = 255 - reference[:, :, 0]
    candidate[:, :, 1] = 50
    snapshots = reference.copy(), candidate.copy()
    per_channel = [
        structural_similarity(reference[:, :, c], candidate[:, :, c], data_range=255,
                              gaussian_weights=True, sigma=1.5, win_size=11,
                              use_sample_covariance=False, K1=0.01, K2=0.03)
        for c in range(3)
    ]
    scores = calculate_quality_metrics(reference, candidate, CONFIG)
    assert scores["ssim"] == pytest.approx(np.mean(per_channel), abs=1e-12)
    np.testing.assert_array_equal(reference, snapshots[0])
    np.testing.assert_array_equal(candidate, snapshots[1])
    assert calculate_ssim(reference, 255 - reference) < 0


@pytest.mark.parametrize("metric", [calculate_mse, calculate_psnr, calculate_ssim])
def test_bad_image_pairs(metric):
    a = constant(60)
    for b in (None, a[:-1], a[:, :-1], a[:, :, :2], a[:, :, 0], a.astype(float),
              np.zeros((17, 23, 4), np.uint8), a[:0]):
        with pytest.raises(ValueError):
            metric(a, b)
        with pytest.raises(ValueError):
            metric(b, a)


@pytest.mark.parametrize("bad_range", [0, 1, -255, 256, math.inf, math.nan, "255", None])
def test_invalid_range(bad_range):
    a = constant(100)
    with pytest.raises(ValueError, match="data_range"):
        calculate_quality_metrics(a, a, {**CONFIG, "data_range": bad_range})
    with pytest.raises(ValueError, match="data_range"):
        calculate_ssim(a, a, data_range=bad_range)


def test_ssim_window():
    a = constant(100)
    for small in (a[:10], a[:, :10]):
        with pytest.raises(ValueError, match="11"):
            calculate_ssim(small, small)
    assert calculate_ssim(a[:11, :11], a[:11, :11]) == 1
    with pytest.raises(ValueError, match="win_size"):
        calculate_ssim(a, a, win_size=10)


@pytest.mark.parametrize("seed", [1, 42, 342])
def test_psnr_agrees_with_opencv_for_nonzero_error(seed):
    a, b = np.random.default_rng(seed).integers(256, size=(2, 23, 41, 3), dtype=np.uint8)
    assert calculate_mse(a, b) > 0
    assert calculate_psnr(a, b) == pytest.approx(cv2.PSNR(a, b, 255), abs=1e-10)


def test_undefined_and_infinite_aggregates_use_json_status():
    import pandas as pd

    from src.experiments import _metric_means

    record = {"mse": 0.0, "ssim": 1.0, "psnr_db": math.inf, "delta_ssim": 0.0,
              "delta_psnr_db": -math.inf, "mse_reduction": 0.0, "mse_reduction_percent": None}
    means = _metric_means(pd.DataFrame([record, {**record, "mse_reduction_percent": 50}]))
    assert means["mean_psnr_db"] is None and means["mean_psnr_db_status"] == "positive_infinity"
    assert means["mean_delta_psnr_db_status"] == "negative_infinity"
    assert means["mean_mse_reduction_percent"] is None
    assert means["mean_mse_reduction_percent_status"] == "undefined"
    json.dumps(means, allow_nan=False)
