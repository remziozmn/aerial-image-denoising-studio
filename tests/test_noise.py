"""Gürültü matematiğini, deney listelerini ve tekrar üretilebilirliği sınar."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src import dataset, experiments
from src.noise import (
    add_gaussian_noise, add_salt_pepper_noise, generate_noisy_image, noise_seed,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return json.loads((ROOT / "config/experiment_config.json").read_text(encoding="utf-8"))


@pytest.fixture
def rgb():
    return np.full((13, 31, 3), [45, 127, 222], dtype=np.uint8)


def test_noise_config(config):
    assert config["random_seed"] == 42 and config["image_mode"] == "RGB"
    assert config["noise"] == {
        "gaussian": {"mean": 0.0, "sigma_levels": [5, 10, 20, 30, 50]},
        "salt_pepper": {"density_levels": [0.01, 0.03, 0.05, 0.10, 0.20], "salt_ratio": 0.5},
    }
    config["noise"]["gaussian"]["sigma_levels"][0] = -1
    with pytest.raises(ValueError):
        experiments.noise_levels(config)


def test_gaussian_zero_invalid_and_rounding(rgb):
    rng = np.random.default_rng(71)
    same = add_gaussian_noise(rgb, 0, rng)
    np.testing.assert_array_equal(same, rgb)
    assert not np.shares_memory(same, rgb)
    with pytest.raises(ValueError, match="sigma"):
        add_gaussian_noise(rgb, -1, rng)
    np.testing.assert_array_equal(add_gaussian_noise(rgb, 0, rng, 0.6), rgb + 1)


def test_no_wraparound_or_input_mutation(rgb):
    original = rgb.copy()
    rng = np.random.default_rng(2)
    for mean, expected in [(300, 255), (-300, 0)]:
        result = add_gaussian_noise(rgb, 0, rng, mean)
        assert result.dtype == np.uint8 and result.shape == rgb.shape
        assert (result == expected).all()
    np.testing.assert_array_equal(rgb, original)


def test_gaussian_raw_draw_and_difference_statistics(config):
    image = np.full((419, 521, 3), [0, 128, 255], dtype=np.uint8)
    sigma = 17
    result, stats, raw = generate_noisy_image(
        image, "large", "gaussian", sigma, config, return_details=True
    )
    # Normal dağılım için ortalamanın ve standart sapmanın altı standart hatası.
    assert abs(raw.mean(dtype=np.float64)) < 6 * sigma / np.sqrt(raw.size)
    assert abs(raw.std(dtype=np.float64) - sigma) < 6 * sigma / np.sqrt(2 * (raw.size - 1))
    assert raw.shape == image.shape and raw.dtype == np.float32
    assert not np.array_equal(raw[:, :, 0], raw[:, :, 1])
    values = image.astype(np.float32) + raw
    expected = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(result, expected)
    assert result.min() == 0 and result.max() == 255
    diff = result.astype(np.int16) - image.astype(np.int16)
    assert stats["raw_mean"] == pytest.approx(raw.mean(dtype=np.float64))
    assert stats["raw_std"] == pytest.approx(raw.std(dtype=np.float64))
    assert stats["difference_std"] == pytest.approx(diff.std())
    assert stats["difference_mean"] == pytest.approx(diff.mean())
    assert stats["lower_clip_ratio"] == pytest.approx((values < 0).mean())
    assert stats["upper_clip_ratio"] == pytest.approx((values > 255).mean())
    assert stats["difference_std"] < stats["raw_std"]


@pytest.mark.parametrize("density,ratio", [(-0.1, 0.5), (1.1, 0.5), (0.2, -1), (0.2, 1.1),
                                            (np.nan, 0.2), (0.3, np.nan)])
def test_invalid_impulse_parameters(rgb, density, ratio):
    with pytest.raises(ValueError):
        add_salt_pepper_noise(rgb, density, np.random.default_rng(1), ratio)


@pytest.mark.parametrize("density,ratio", [(0, 0.5), (1, 0.5), (0.37, 0.2), (0.58, 1), (0.1, 0)])
def test_salt_pepper_counts_channels_and_copy(rgb, density, ratio):
    original = rgb.copy()
    result = add_salt_pepper_noise(rgb, density, np.random.default_rng(8), ratio)
    assert result.shape == rgb.shape and result.dtype == np.uint8
    assert not np.shares_memory(result, rgb)
    np.testing.assert_array_equal(rgb, original)
    salt = (result == 255).all(axis=2)
    pepper = (result == 0).all(axis=2)
    selected = round(rgb.shape[0] * rgb.shape[1] * density)
    assert salt.sum() == round(selected * ratio)
    assert pepper.sum() == selected - salt.sum()
    assert np.count_nonzero(np.any(result != rgb, axis=2)) == selected
    np.testing.assert_array_equal(result[~(salt | pepper)], rgb[~(salt | pepper)])


def test_already_white_pixels_are_selected_but_unchanged(config):
    white = np.full((7, 19, 3), 255, dtype=np.uint8)
    result, stats, _ = generate_noisy_image(
        white, "white", "salt_pepper", 1, config, return_details=True
    )
    assert stats["selected_pixels"] == 133 and stats["selection_ratio"] == 1
    assert stats["changed_pixels"] == stats["pepper_pixels"] < 133
    assert stats["changed_ratio"] == pytest.approx((result == 0).all(axis=2).mean())


@pytest.mark.parametrize("kind,level", [("gaussian", 11), ("salt_pepper", 0.3)])
def test_seed_replay_order_independence_and_repetitions(config, rgb, kind, level):
    ids = ["one", "two", "three"]
    first = {i: generate_noisy_image(rgb, i, kind, level, config) for i in ids}
    replay = {i: generate_noisy_image(rgb, i, kind, level, config) for i in reversed(ids)}
    for i in ids:
        np.testing.assert_array_equal(first[i], replay[i])
    assert not np.array_equal(first["one"], first["two"])
    repeat = generate_noisy_image(rgb, "one", kind, level, config, repetition_index=1)
    assert not np.array_equal(first["one"], repeat)
    seed = noise_seed(config["random_seed"], "one", kind, level)
    function = add_gaussian_noise if kind == "gaussian" else add_salt_pepper_noise
    np.testing.assert_array_equal(first["one"], function(rgb, level, np.random.default_rng(seed)))
    config["random_seed"] += 1
    assert not np.array_equal(first["one"], generate_noisy_image(rgb, "one", kind, level, config))


def test_seed_depends_on_entire_condition():
    key = [42, "one", "gaussian", 5, 0]
    seeds = {noise_seed(*key)}
    for i, change in enumerate([7, "two", "salt_pepper", 10, 1]):
        changed = key.copy()
        changed[i] = change
        seeds.add(noise_seed(*changed))
    assert len(seeds) == 6
    assert noise_seed(*key) == noise_seed(42, "one", "gaussian", 5.0)


def test_duplicate_exclusion_and_deterministic_pilot_repair():
    rows = [
        {"image_id": f"id{i}", "class_name": "airplane", "filename": f"airplane{i:02d}.tif",
         "relative_path": f"airplane/airplane{i:02d}.tif",
         "is_duplicate": i in (1, 2), "is_readable": True} for i in range(1, 9)
    ]
    inventory = pd.DataFrame(rows)
    pilot = inventory.iloc[1:6][dataset.SAMPLE_COLUMNS]
    groups = [[rows[1]["relative_path"], rows[0]["relative_path"]]]
    fixed, evaluation, excluded = dataset.experiment_splits(inventory, pilot, groups)
    assert excluded.image_id.tolist() == ["id2"] and excluded.original_image_id.iloc[0] == "id1"
    assert fixed.image_id.tolist() == ["id7", "id3", "id4", "id5", "id6"]
    assert "id1" in set(evaluation.image_id)
    assert not set(fixed.image_id).intersection(evaluation.image_id)
    assert set(pd.concat([fixed, evaluation, excluded]).image_id) == set(inventory.image_id)
    replay, _, _ = dataset.experiment_splits(inventory.iloc[::-1], pilot, groups)
    pd.testing.assert_frame_equal(fixed, replay)


def test_pilot_tables_and_pooled_stats(tmp_path, config):
    # Küçük matrisler yalnızca geçici dizinde kullanılır.
    rows = []
    for i, width in enumerate((41, 97)):
        name = f"{i}.png"
        cv2.imencode(".png", np.full((61, width, 3), 125, dtype=np.uint8))[1].tofile(tmp_path / name)
        rows.append({"class_name": "test", "filename": name, "image_id": name, "relative_path": name})
    tables, histograms, _ = experiments.run_pilot(tmp_path, pd.DataFrame(rows), config, {})
    summary = experiments.summarize_noise(tables, histograms)
    experiments.save_noise_results(tmp_path, tables, summary)
    for kind, table in tables.items():
        saved = pd.read_csv(tmp_path / f"{kind}_noise_validation.csv")
        assert len(saved) == 10
        assert not saved.duplicated(["image_id", "noise_level"]).any()
        assert set(saved.seed.map(int)) == set(table.seed.map(int))
        assert saved.validation_passed.all()
    assert summary["total_applications"] == summary["unique_seeds"] == 20
    assert all(x["histogram_count"] == 61 * 138 * 3 for x in summary["gaussian"])
    assert json.loads((tmp_path / "noise_summary.json").read_text()) == summary
    example = pd.DataFrame({"raw_mean": [0, 4], "raw_std": [0, 0], "channel_count": [1, 3]})
    assert experiments.pooled_moments(example, "raw") == pytest.approx(
        {"raw_mean": 3, "raw_std": np.sqrt(3)}
    )


def test_partitions_are_disjoint_by_decoded_pixels(tmp_path):
    folder = tmp_path / "Images/airplane"
    folder.mkdir(parents=True)
    for i in range(1, 9):
        value = 1 if i == 2 else i
        pixels = np.full((7, 11, 3), value, dtype=np.uint8)
        cv2.imencode(".tif", pixels)[1].tofile(folder / f"airplane{i:02d}.tif")
    inventory, groups = dataset.build_inventory(folder.parent, tmp_path)
    pilot = dataset.select_samples(inventory, 5, 42)
    pilot, evaluation, excluded = dataset.experiment_splits(inventory, pilot, groups)

    def contents(frame):
        return {dataset.pixel_digest(dataset.read_image(tmp_path / p)) for p in frame.relative_path}

    assert not contents(pilot) & contents(evaluation)
    assert len(contents(pilot) | contents(evaluation)) == 7
    assert contents(excluded) <= contents(evaluation)
    assert excluded.filename.tolist() == ["airplane02.tif"]
    assert "airplane01.tif" in set(evaluation.filename)


def test_selected_positions_are_the_only_modified_pixels(rgb):
    seed = 803
    density = 0.35
    total = rgb.shape[0] * rgb.shape[1]
    n = round(density * total)
    indices = np.random.default_rng(seed).choice(total, n, replace=False)
    selected = np.zeros(total, dtype=bool)
    selected[indices] = True
    result = add_salt_pepper_noise(rgb, density, np.random.default_rng(seed))
    np.testing.assert_array_equal(np.any(result != rgb, axis=2).ravel(), selected)
    assert (result.reshape(-1, 3)[indices[:round(n / 2)]] == 255).all()
    assert (result.reshape(-1, 3)[indices[round(n / 2):]] == 0).all()
