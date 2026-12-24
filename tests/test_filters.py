"""Üç OpenCV filtresinin girişlerini, çıktılarını ve ortak deney akışını sınar."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import experiments, filters
from src.noise import generate_noisy_image, noise_seed


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return json.loads((ROOT / "config/experiment_config.json").read_text(encoding="utf-8"))


@pytest.fixture
def params(config):
    return config["filters"]


@pytest.fixture
def rgb():
    return np.random.default_rng(234).integers(0, 256, (31, 47, 3), dtype=np.uint8)


def test_baseline_config(params):
    assert params == {
        "gaussian": {"kernel_size": 5, "sigma_x": 1.0, "sigma_y": 1.0},
        "median": {"kernel_size": 3},
        "bilateral": {"diameter": 5, "sigma_color": 50.0, "sigma_space": 3.0},
    }


def direct_outputs(image, params):
    """Bağımsız karşılaştırmada da aynı kenar koşullarını kullanır."""
    g, m, b = params["gaussian"], params["median"], params["bilateral"]
    return {
        "gaussian": cv2.GaussianBlur(image, (g["kernel_size"],) * 2, sigmaX=g["sigma_x"],
                                     sigmaY=g["sigma_y"], borderType=cv2.BORDER_REPLICATE),
        "median": cv2.medianBlur(image, m["kernel_size"]),
        "bilateral": cv2.bilateralFilter(image, b["diameter"], b["sigma_color"],
                                         b["sigma_space"], borderType=cv2.BORDER_REPLICATE),
    }


@pytest.mark.parametrize("name", filters.FILTER_NAMES)
def test_direct_opencv_equality_and_repeatability(name, params, rgb):
    before = rgb.copy()
    expected = direct_outputs(before, params)[name]
    output = filters.apply_filter(rgb, name, params[name])
    assert output.shape == before.shape and output.dtype == np.uint8
    assert 0 <= output.min() <= output.max() <= 255
    assert not np.shares_memory(rgb, output)
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(filters.apply_filter(rgb, name, params[name]), output)
    np.testing.assert_array_equal(rgb, before)


def test_nondefault_parameters_are_used(params, rgb):
    params["gaussian"].update(kernel_size=7, sigma_x=2.1, sigma_y=0.7)
    params["median"]["kernel_size"] = 5
    params["bilateral"].update(diameter=7, sigma_color=85.0, sigma_space=1.2)
    outputs = filters.apply_all_filters(rgb, params)
    for name, expected in direct_outputs(rgb, params).items():
        np.testing.assert_array_equal(outputs[name], expected)


@pytest.mark.parametrize("name", filters.FILTER_NAMES)
def test_constant_asymmetric_rgb_and_nonstandard_size(params, name):
    image = np.full((256, 253, 3), [17, 83, 211], np.uint8)
    before = image.copy()
    result = filters.apply_filter(image, name, params[name])
    # Bilateral ağırlıkların son yuvarlaması için en fazla bir yoğunluk birimi.
    tolerance = 1 if name == "bilateral" else 0
    np.testing.assert_allclose(result, before, atol=tolerance, rtol=0)
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("name", filters.FILTER_NAMES)
@pytest.mark.parametrize("value", [-3, 0, 1, 2, 4, 3.5, True, None])
def test_bad_sizes(name, value, params, rgb):
    field = "diameter" if name == "bilateral" else "kernel_size"
    params[name][field] = value
    with pytest.raises(ValueError):
        filters.apply_filter(rgb, name, params[name])


@pytest.mark.parametrize("name,field", [
    ("gaussian", "sigma_x"), ("gaussian", "sigma_y"),
    ("bilateral", "sigma_color"), ("bilateral", "sigma_space"),
])
@pytest.mark.parametrize("value", [0, -0.02, np.nan, np.inf, -np.inf, True, "1"])
def test_bad_sigmas(name, field, value, params, rgb):
    params[name][field] = value
    with pytest.raises(ValueError, match=field):
        filters.apply_filter(rgb, name, params[name])


@pytest.mark.parametrize("value", [0, 255])
def test_single_impulse_on_flat_surface(value, params):
    flat = np.full((9, 13, 3), [30, 100, 201], dtype=np.uint8)
    noisy = flat.copy()
    noisy[4, 6] = value
    filtered = filters.apply_median_filter(noisy, **params["median"])
    np.testing.assert_array_equal(filtered, flat)
    assert (noisy[4, 6] == value).all()


@pytest.mark.parametrize("name", filters.FILTER_NAMES)
def test_invalid_images(name, params, rgb):
    for image in (None, rgb.astype(np.float32), rgb[:, :, 0], rgb[:, :, :1], rgb[:, :, :2],
                  np.zeros((31, 47, 4), np.uint8), rgb[:0], rgb[None, ...]):
        with pytest.raises(ValueError):
            filters.apply_filter(image, name, params[name])


def test_invalid_dispatch(params, rgb):
    with pytest.raises(ValueError, match="Bilinmeyen filtre"):
        filters.apply_filter(rgb, "unsupported", {})
    with pytest.raises(ValueError):
        filters.apply_filter(rgb, "gaussian", {})
    with pytest.raises(ValueError):
        filters.apply_all_filters(rgb, {"median": params["median"]})


def test_all_filters_use_the_same_unmodified_array(monkeypatch, params, rgb):
    original = rgb.copy()
    received = []
    apply = filters.apply_filter

    def record(image, name, parameters):
        received.append(image)
        assert not image.flags.writeable
        np.testing.assert_array_equal(image, original)
        return apply(image, name, parameters)

    monkeypatch.setattr(filters, "apply_filter", record)
    outputs = filters.apply_all_filters(rgb, params)
    assert len(received) == 3 and all(x is received[0] for x in received)
    assert np.shares_memory(received[0], rgb)
    assert rgb.flags.writeable
    for name, expected in direct_outputs(original, params).items():
        np.testing.assert_array_equal(outputs[name], expected)
    np.testing.assert_array_equal(rgb, original)


def test_validation_detects_changed_input_and_invalid_result(rgb):
    noisy = rgb.copy()
    before = noisy.copy()
    noisy[0, 0] ^= 255
    bad = np.full((12, 7, 4), 500, dtype=np.int16)
    report = experiments.validate_filter_output(bad, rgb, noisy, rgb.copy(), before)
    for field in ["validation_passed", "shape_preserved", "channels_preserved",
                  "dtype_preserved", "noisy_input_unchanged", "range_valid"]:
        assert not report[field]
    assert report["original_unchanged"]


def test_filter_csv_and_single_draw_per_condition(tmp_path, config, rgb, monkeypatch):
    # Bu küçük geçici örnek yalnızca test dizininde işlenir.
    cv2.imencode(".png", rgb[:, :, ::-1])[1].tofile(tmp_path / "input.png")
    pilot = pd.DataFrame([{"image_id": "unit", "filename": "input.png", "class_name": "test",
                           "relative_path": "input.png"}])
    references, expected = {}, {}
    for kind, values in experiments.noise_levels(config).items():
        for level in values:
            key = ("unit", kind, level)
            noisy = generate_noisy_image(rgb, *key, config)
            references[key] = (noise_seed(config["random_seed"], *key),
                               hashlib.sha256(noisy.tobytes()).hexdigest())
            expected[key] = noisy

    calls = []

    def draw(image, image_id, kind, level, config, repetition_index):
        assert repetition_index == 0
        calls.append((image_id, kind, level))
        return generate_noisy_image(image, image_id, kind, level, config, repetition_index)

    monkeypatch.setattr(experiments, "generate_noisy_image", draw)
    selected = next(iter(expected))
    table, examples = experiments.run_filter_pilot(tmp_path, pilot, config, references, {selected})
    assert len(calls) == len(set(calls)) == 10
    assert list(examples) == [selected]
    np.testing.assert_array_equal(examples[selected][1], expected[selected])
    summary = experiments.save_filter_results(tmp_path, table, config, {})
    saved = pd.read_csv(tmp_path / "filter_validation.csv", dtype={"seed": str})
    assert len(saved) == 30 and saved.validation_passed.all()
    assert saved.groupby(["noise_type", "noise_level"]).noisy_sha256.nunique().eq(1).all()
    for row in saved.itertuples():
        key = (row.image_id, row.noise_type, row.noise_level)
        assert (int(row.seed), row.noisy_sha256) == references[key]
        assert json.loads(row.filter_parameters) == config["filters"][row.filter_name]
    assert summary["by_filter"] == dict.fromkeys(filters.FILTER_NAMES, 10)
    assert summary["successful_validations"] == 30 and not summary["errors"]
    assert json.loads((tmp_path / "filter_summary.json").read_text()) == summary
    references[selected] = (0, "mismatch")
    with pytest.raises(ValueError, match="eşleşmeyen"):
        experiments.run_filter_pilot(tmp_path, pilot, config, references, {selected})
