"""Aşama 7 taramasını küçük kontrollü örneklerle ve kayıtlı deneylerle denetler."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from tests.archive_checks import require_full_tables, verify_compact_files

from src import optimization as opt
from src import optimization_report as report
from src.experiments import benchmark_settings
from src.noise import generate_noisy_image, noise_seed


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/experiment_config.json").read_text(encoding="utf-8"))
SEARCH = json.loads((ROOT / "config/optimization_config.json").read_text(encoding="utf-8"))
GRID = opt.parameter_grid(SEARCH, CONFIG["filters"])
OUTPUT = ROOT / "results/optimization" / SEARCH["optimization_id"]
METRICS = OUTPUT / "metrics"


def test_grid_counts_ids_and_baselines():
    assert GRID.filter_name.value_counts().to_dict() == {"gaussian": 24, "median": 4, "bilateral": 112}
    assert len(GRID) == GRID.parameter_id.nunique() == GRID.filter_parameters.nunique() == 140
    assert GRID[GRID.is_baseline].parameter_id.tolist() == ["G009", "M001", "B038"]
    for row in GRID[GRID.is_baseline].itertuples():
        assert json.loads(row.filter_parameters) == CONFIG["filters"][row.filter_name]
    gaussian = GRID[GRID.filter_name == "gaussian"]
    assert gaussian.sigma_x.eq(gaussian.sigma_y).all()
    assert set(gaussian.sigma_x) == {0.5, 0.8, 1, 1.5, 2, 2.5}
    assert set(GRID.diameter.dropna()) == {3, 5, 7, 9}
    assert set(GRID.sigma_space.dropna()) == {1, 3, 5, 10}
    assert set(GRID.sigma_color.dropna()) == {15, 25, 50, 75, 100, 150, 200}
    assert GRID.equals(opt.parameter_grid(SEARCH, CONFIG["filters"]))


@pytest.mark.parametrize("kernels", [[3, 3, 7, 9], [5, 7, 9, 11], [3, 5]])
def test_grid_rejects_duplicates_missing_baseline_or_incomplete(kernels):
    settings = {**SEARCH, "median": {"kernel_sizes": kernels}}
    with pytest.raises(ValueError):
        opt.parameter_grid(settings, CONFIG["filters"])


def test_noise_conditions():
    assert CONFIG["random_seed"] == 42 and 1 <= SEARCH["workers"] <= 4
    assert opt.condition_list(CONFIG) == (
        [("gaussian", level) for level in [5, 10, 20, 30, 50]] +
        [("salt_pepper", level) for level in [0.01, 0.03, 0.05, 0.10, 0.20]]
    )


def test_boundary_flags():
    flags = report.parameter_boundaries(GRID)
    assert flags["G001"] == "kernel_size=min|sigma=min"
    assert flags["G009"] == ""
    assert flags["M004"] == "kernel_size=max"
    assert flags["B112"] == "diameter=max|sigma_color=max|sigma_space=max"


@pytest.fixture
def sample(tmp_path):
    image = np.random.default_rng(722).integers(0, 256, (14, 17, 3), np.uint8)
    cv2.imencode(".png", image[:, :, ::-1])[1].tofile(tmp_path / "test.png")
    row = {"image_id": "test", "relative_path": "test.png", "filename": "test.png",
           "class_name": "sample", "width": 17, "height": 14}
    references = {}
    for kind, level in opt.condition_list(CONFIG):
        key = ("test", kind, level)
        noisy = generate_noisy_image(image, *key, CONFIG)
        references[key] = noise_seed(42, *key), hashlib.sha256(noisy).hexdigest()
    return row, references, opt.candidate_list(GRID[GRID.is_baseline])


def test_same_noisy_object_and_single_reference_score(sample, tmp_path, monkeypatch):
    row, refs, candidates = sample
    inputs, scored, draws = [], [], []
    replay, apply, score = opt.exp.replay_noise, opt.apply_filter, opt.calculate_quality_metrics

    def record_draw(*args):
        result = replay(*args)
        draws.append(result[0])
        return result

    def record_input(image, name, params):
        assert not image.flags.writeable
        inputs.append(image)
        return apply(image, name, params)

    def record_score(reference, candidate, cfg):
        scored.append((reference, candidate))
        return score(reference, candidate, cfg)

    monkeypatch.setattr(opt.exp, "replay_noise", record_draw)
    monkeypatch.setattr(opt, "apply_filter", record_input)
    monkeypatch.setattr(opt, "calculate_quality_metrics", record_score)
    rows, arrays, _ = opt.scan_image(tmp_path, row, CONFIG, candidates, refs)
    assert len(rows) == len(inputs) == 30
    assert len(draws) == len(arrays) == 10 and len(scored) == 40
    for i, source in enumerate(draws):
        assert all(image is source for image in inputs[3*i:3*i+3])
        assert scored[4*i][1] is source
        np.testing.assert_array_equal(arrays[i], source)
    assert all(pair[0] is scored[0][0] for pair in scored)
    for item in rows:
        assert item["seed"] == str(refs["test", item["noise_type"], item["noise_level"]][0])
        assert item["delta_psnr_db"] == pytest.approx(item["psnr_db"] - item["noisy_psnr_db"])
        assert item["delta_ssim"] == pytest.approx(item["ssim"] - item["noisy_ssim"])


@pytest.mark.parametrize("problem", ["incomplete", "duplicate", "seed", "missing_score"])
def test_bad_result_rejected(sample, tmp_path, problem):
    row, refs, candidates = sample
    rows, _, _ = opt.scan_image(tmp_path, row, CONFIG, candidates, refs)
    if problem == "incomplete":
        rows.pop()
    elif problem == "duplicate":
        rows[-1] = rows[-2]
    elif problem == "seed":
        rows[0]["seed"] = str(int(rows[0]["seed"]) + 1)
    else:
        rows[0]["ssim"] = np.nan
    with pytest.raises(ValueError):
        opt.check_records(rows, row, opt.condition_list(CONFIG), candidates, refs)


def test_checkpoint_reuse_and_corruption(sample, tmp_path):
    row, refs, candidates = sample
    data, inputs, elapsed = opt.scan_image(tmp_path, row, CONFIG, candidates, refs)
    path = tmp_path / "test.npz"
    info = (row, opt.condition_list(CONFIG), candidates, refs)
    opt.save_checkpoint(path, "v1", data, inputs, elapsed)
    rows, restored, seconds = opt.read_checkpoint(path, "v1", *info)
    assert rows == data and seconds == elapsed
    np.testing.assert_array_equal(restored, inputs)
    assert opt.read_checkpoint(path, "v2", *info) is None
    opt.save_checkpoint(path, "v1", data[:-1], inputs, elapsed)
    assert opt.read_checkpoint(path, "v1", *info) is None
    damaged = inputs.copy()
    damaged[0, 3, 4, 0] ^= 1
    opt.save_checkpoint(path, "v1", data, damaged, elapsed)
    assert opt.read_checkpoint(path, "v1", *info) is None
    path.write_bytes(path.read_bytes()[:100])
    assert opt.read_checkpoint(path, "v1", *info) is None


def test_signature_depends_on_settings_and_inputs(sample):
    row, refs, _ = sample
    pilot = pd.DataFrame([row])
    signature = opt.signature(CONFIG, SEARCH, GRID, pilot, refs)
    changed = dict(CONFIG, random_seed=30)
    assert signature != opt.signature(changed, SEARCH, GRID, pilot, refs)
    assert signature != opt.signature(CONFIG, dict(SEARCH, workers=2), GRID, pilot, refs)
    assert signature != opt.signature(CONFIG, SEARCH, GRID, pilot, {})


def test_resume_does_not_submit_completed_image(sample, tmp_path, monkeypatch):
    row, refs, candidates = sample
    pilot = pd.DataFrame([row])
    grid = GRID[GRID.is_baseline]
    fingerprint = opt.signature(CONFIG, SEARCH, grid, pilot, refs)
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    data, inputs, elapsed = opt.scan_image(tmp_path, row, CONFIG, candidates, refs)
    opt.save_checkpoint(folder / "test.npz", fingerprint, data, inputs, elapsed)
    metadata = {"signature": fingerprint, "serial_check": ["G009", "M001", "B038"],
                "completed_images": 1}
    opt.exp.write_json(folder / "progress.json", metadata)
    monkeypatch.setattr(opt, "ProcessPoolExecutor", lambda **kwargs: pytest.fail("Beklenmeyen çağrı"))
    assert opt.run_search(tmp_path, tmp_path, CONFIG, SEARCH, pilot, grid, refs) == metadata
    (folder / "progress.json").write_text('{"signature":', encoding="utf-8")
    restored = opt.run_search(tmp_path, tmp_path, CONFIG, SEARCH, pilot, grid, refs)
    assert restored["completed_images"] == restored["resumed_images"] == 1
    assert restored["serial_check"] == metadata["serial_check"]


def fake_candidates(psnr, ssim, sizes=None, family="gaussian"):
    n = len(psnr)
    return pd.DataFrame({
        "filter_name": family, "noise_type": "gaussian", "noise_level": 20,
        "parameter_id": [f"{family[0].upper()}{i:03d}" for i in range(1, n+1)],
        "neighborhood_size": sizes or [3]*n, "mean_psnr_db": psnr, "mean_ssim": ssim,
    })


def winners(table):
    chosen = report.select_parameters(report.rank_candidates(table))
    return dict(zip(chosen.criterion, chosen.parameter_id))


def test_optimal_and_balanced_rank():
    data = fake_candidates([35, 34, 30, 32], [0.6, 0.85, 0.95, 0.7])
    result = report.rank_candidates(data)
    assert result.rank_psnr.tolist() == [1, 2, 4, 3]
    assert result.rank_ssim.tolist() == [4, 2, 1, 3]
    assert result.balanced_rank.tolist() == [2.5, 2, 2.5, 3]
    assert winners(data) == {"psnr": "G001", "ssim": "G003", "balanced": "G002"}


def test_average_rank_and_family_independence():
    first = fake_candidates([31, 31, 32], [0.8, 0.9, 0.9])
    second = fake_candidates([55, 45], [0.7, 0.8], family="median")
    ranked = report.rank_candidates(pd.concat([first, second], ignore_index=True))
    assert ranked.rank_psnr.tolist() == [2.5, 2.5, 1, 1, 2]
    assert ranked.rank_ssim.tolist() == [3, 1.5, 1.5, 2, 1]
    assert len(report.select_parameters(ranked)) == 6


@pytest.mark.parametrize("psnr,ssim,sizes,criterion,expected", [
    ([32, 32], [0.7, 0.8], [3, 9], "psnr", "G002"),
    ([30, 32], [0.8, 0.8], [3, 9], "ssim", "G002"),
    ([30, 32], [0.8, 0.7], [9, 3], "balanced", "G001"),
    ([32, 32], [0.8, 0.8], [9, 3], "balanced", "G002"),
    ([32, 32], [0.8, 0.8], [3, 3], "psnr", "G001"),
    ([32, 32], [0.8, 0.8], [3, 3], "ssim", "G001"),
    ([32, 32], [0.8, 0.8], [3, 3], "balanced", "G001"),
])
def test_tie_breaks(psnr, ssim, sizes, criterion, expected):
    assert winners(fake_candidates(psnr, ssim, sizes).iloc[::-1])[criterion] == expected


def test_negative_gains_preserved():
    table = fake_candidates([31, 32], [0.92, 0.88]).assign(
        mean_mse=[70, 69], filter_parameters=["{}", "{}"], is_baseline=[True, False],
        noisy_psnr_db=33, noisy_ssim=0.95, noisy_mse=60, mean_delta_psnr_db=[-2, -1],
        mean_delta_ssim=[-0.03, -0.07], mean_mse_reduction_percent=[-16.67, -15])
    comparison = report.compare_choices(table, table.iloc[[1]].assign(criterion="psnr"))
    assert comparison.ssim_gain.iloc[0] == pytest.approx(-0.04)
    assert comparison.psnr_gain_db.iloc[0] == 1
    assert comparison.mean_delta_psnr_db.iloc[0] == -1


def test_benchmark_deduplication_and_repetitions(sample, tmp_path, monkeypatch):
    row, refs, candidates = sample
    pilot = pd.DataFrame([dict(row, image_id=f"test{i}") for i in range(3)])
    fixed = GRID[GRID.is_baseline].assign(mean_psnr_db=30.0, mean_ssim=0.9)
    summary = pd.concat([fixed.assign(noise_type=k, noise_level=v) for k, v in opt.condition_list(CONFIG)])
    selected = pd.concat([summary.assign(criterion=role) for role in report.CRITERIA])
    plan = report.benchmark_plan(summary, selected)
    assert len(plan) == 30 and plan.roles.eq("baseline|psnr|ssim|balanced").all()
    image = opt.read_image(tmp_path / row["relative_path"])
    arrays = np.stack([image]*10)
    calls = []

    def prepare(array, name, params):
        def invoke():
            calls.append(name)
            return array.copy()
        return invoke

    monkeypatch.setattr(report, "prepare_filter", prepare)
    with benchmark_settings(CONFIG["benchmark"]):
        table, warm = report.benchmark_selected(pilot, plan, CONFIG, lambda _: (arrays, list(range(10))))
    assert warm == {"G009": 3, "M001": 3, "B038": 3}
    assert len(table) == 90 and len(calls) == 9 + 90*5
    assert table.groupby(["benchmark_id", "family_position"]).size().eq(1).all()
    assert len(report.timing_statistics(table, plan)) == 30
    with pytest.raises(ValueError):
        report.validate_timings(table.iloc[1:], plan, 3, 5)


def test_cross_validation_detects_large_seed_change(sample, tmp_path):
    row, refs, candidates = sample
    data, _, _ = opt.scan_image(tmp_path, row, CONFIG, candidates, refs)
    raw = pd.DataFrame(data).assign(is_baseline=True)
    raw["filter_parameters"] = raw.parameter_id.map(GRID.set_index("parameter_id").filter_parameters)
    raw["seed"] = str(2**63+1)
    old = raw.rename(columns={"filter_name": "method"}).copy()
    old.loc[0, "seed"] = str(2**63)
    old.loc[1, "ssim"] += 0.001
    old.loc[2, "filter_parameters"] = "{}"
    check = report.cross_validate_stage6(raw, old)
    assert not check["passed"] and check["matched_baselines"] == 27
    assert {f for e in check["errors"] for f in e.get("fields", [])} == {
        "seed", "ssim", "filter_parameters"}


def read_table(name):
    return pd.read_csv(METRICS / f"{name}.csv", dtype={"seed": str})


def test_optimization_summaries():
    verify_compact_files(OUTPUT)
    result = json.loads((METRICS / "optimization_summary.json").read_text(encoding="utf-8"))
    assert result["status"] == "complete" and not result["errors"]
    assert result["counts"]["filtered_evaluations"] == 147000
    assert result["counts"]["timing_measurements"] == 33600
    summary = read_table("optimization_parameter_summary")
    assert len(summary) == 1400 and summary.sample_count.eq(105).all()
    assert not summary.duplicated(["noise_type", "noise_level", "parameter_id"]).any()
    assert set(summary.parameter_id) == set(GRID.parameter_id)
    selected = report.select_parameters(report.rank_candidates(summary))
    for role in report.CRITERIA:
        saved = read_table(f"best_{role}_parameters")
        assert len(saved) == 30
        assert saved.parameter_id.tolist() == selected[selected.criterion == role].parameter_id.tolist()
    export = json.loads((ROOT / "config/optimized_parameters_v1.json").read_text(encoding="utf-8"))
    assert export == report.parameter_export(selected, SEARCH)
    assert len(read_table("optimized_timing_summary")) == 64
    assert len(read_table("baseline_vs_optimized")) == 90


def test_real_optimization_tables():
    require_full_tables(METRICS, ["optimization_raw_results.csv", "optimized_timing.csv"])
    result = json.loads((METRICS / "optimization_summary.json").read_text(encoding="utf-8"))
    assert result["status"] == "complete" and result["evaluation_performed"] is False
    config, search, pilot, refs, base = opt.preflight(ROOT)
    raw = read_table("optimization_raw_results")
    assert len(raw) == 147000 and not raw.duplicated(opt.KEY).any()
    assert raw.filter_name.value_counts().to_dict() == {
        "gaussian": 25200, "median": 4200, "bilateral": 117600}
    assert raw.groupby(opt.exp.CONDITION).size().eq(140).all()
    assert raw.groupby(opt.exp.CONDITION).seed.nunique().eq(1).all()
    assert raw.groupby(opt.exp.CONDITION).noisy_sha256.nunique().eq(1).all()
    assert len(set(raw.image_id)) == len(pilot) == 105
    assert len(refs) == raw.seed.nunique() == 1050
    check = report.cross_validate_stage6(raw, base)
    assert check["passed"] and check["matched_baselines"] == 3150 and check["matched_noisy"] == 1050
    saved = json.loads((METRICS / "cross_validation_stage6.json").read_text())
    assert saved["passed"] and saved == result["cross_validation_stage6"]
    assert len(read_table("parameter_grid")) == 140
    recomputed = report.parameter_summary(raw, GRID)
    summary = read_table("optimization_parameter_summary")
    assert len(summary) == 1400 and summary.sample_count.eq(105).all()
    for field in ["mean_mse", "mean_psnr_db", "median_psnr_db", "mean_ssim", "median_ssim",
                  "std_psnr_db", "std_ssim", "mean_delta_psnr_db", "mean_delta_ssim",
                  "mean_mse_reduction_percent", "psnr_improvement_rate", "ssim_improvement_rate",
                  "joint_improvement_rate", "metric_disagreement_rate", "balanced_rank"]:
        np.testing.assert_allclose(recomputed[field], summary[field], atol=1e-11, rtol=1e-11)
    selected = report.select_parameters(recomputed)
    for role in report.CRITERIA:
        chosen = read_table(f"best_{role}_parameters")
        assert len(chosen) == 30 and not chosen.duplicated(opt.GROUP).any()
        assert chosen.parameter_id.tolist() == selected[selected.criterion == role].parameter_id.tolist()
    export = json.loads((ROOT / "config/optimized_parameters_v1.json").read_text(encoding="utf-8"))
    assert export == report.parameter_export(selected, search)
    plan = report.benchmark_plan(recomputed, selected)
    timing = read_table("optimized_timing")
    report.validate_timings(timing, plan, len(pilot), config["benchmark"]["timing_repetitions"])
    assert len(timing) == 105 * len(plan)
    assert result["counts"]["warmup_calls"] == 3 * plan.parameter_id.nunique()
    assert result["counts"]["timing_measurements"] == 5 * len(timing)
    stats = report.timing_statistics(timing, plan)
    saved_times = read_table("optimized_timing_summary")
    assert len(stats) == len(saved_times)
    np.testing.assert_allclose(stats.median_time_ms, saved_times.median_time_ms)
    comparison = report.link_timings(report.compare_choices(recomputed, selected), stats)
    saved_gains = read_table("baseline_vs_optimized")
    assert len(saved_gains) == len(comparison) == 90
    for field in ["psnr_gain_db", "ssim_gain", "mse_reduction_over_baseline", "time_change_ms"]:
        np.testing.assert_allclose(saved_gains[field], comparison[field], atol=1e-11, rtol=1e-11)
    assert len(result["figures"]) == 15
    assert all((OUTPUT / "figures" / name).exists() for name in result["figures"])
