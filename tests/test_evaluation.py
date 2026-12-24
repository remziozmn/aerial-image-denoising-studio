"""Aşama 8 doğrulamalarını küçük örneklerle ve kaydedilmiş sonuçlarla sınar."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from tests.archive_checks import require_full_tables, verify_compact_files

from src import evaluation as ev
from src import evaluation_benchmark as bench
from src import evaluation_report as report
from src import optimization as opt
from src.metrics import calculate_quality_metrics


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/evaluation" / ev.EVALUATION_ID
CONFIG = ev.read_json(ROOT / "config/experiment_config.json")
FROZEN = ev.read_json(ROOT / "config/optimized_parameters_v1.json")
GRID = opt.parameter_grid(ev.read_json(ROOT / "config/optimization_config.json"), CONFIG["filters"])
PLAN = ev.build_plan(CONFIG, FROZEN, GRID)


def test_partition_and_duplicate_identity():
    inventory = pd.read_csv(ROOT / "results/metrics/dataset_inventory.csv")
    parts = [pd.read_csv(ROOT / "data/samples" / f"{name}_samples.csv")
             for name in ("pilot", "evaluation", "excluded")]
    duplicate = inventory[inventory.is_duplicate].relative_path.tolist()
    details = ev.validate_partitions(inventory, *parts, [duplicate])
    assert details["original_images"] == 2100 and details["unique_pixel_contents"] == 2099
    assert details["id_overlap"] == details["pixel_overlap"] == 0
    assert details["excluded"][0]["filename"] == "airplane02.tif"
    counts = details["evaluation_class_counts"]
    assert counts.pop("airplane") == 94 and list(counts.values()) == [95]*20
    assert not set(parts[0].image_id).intersection(parts[1].image_id)
    assert "airplane02.tif" not in set(parts[1].filename)
    with pytest.raises(ValueError):
        ev.validate_partitions(inventory, *parts, [duplicate, parts[1].relative_path[:2].tolist()])
    parts[1].loc[0, "image_id"] = parts[0].image_id.iloc[0]
    with pytest.raises(ValueError):
        ev.validate_partitions(inventory, *parts, [duplicate])


def test_role_plan_and_baseline_mapping():
    assert sum(map(len, PLAN.values())) == 64
    assert len({r.parameter_id for rows in PLAN.values() for r in rows}) == 24
    roles = report.role_map(PLAN)
    assert len(roles) == 130 and roles.groupby(opt.LEVEL).size().eq(13).all()
    for key, choices in PLAN.items():
        assert len({p.parameter_id for p in choices}) == len(choices)
        for p in choices:
            if "baseline" in p.roles:
                assert p.parameters == CONFIG["filters"][p.filter_name]
            for role in set(p.roles)-{"baseline"}:
                params = next(c["filters"] for c in FROZEN["conditions"]
                              if (c["noise_type"], c["noise_level"]) == key)
                assert params[p.filter_name][role] == {
                    "parameter_id": p.parameter_id, "parameters": p.parameters}
    assert [p.roles for p in PLAN["salt_pepper", 0.2] if p.filter_name == "median"] == [
        ("baseline", "psnr", "ssim", "balanced")]


@pytest.mark.parametrize("damage", ["id", "config", "condition", "role"])
def test_plan_rejects_changed_parameters(damage):
    frozen = json.loads(json.dumps(FROZEN))
    first = frozen["conditions"][0]["filters"]["gaussian"]
    if damage == "id":
        first["psnr"]["parameter_id"] = "B001"
    elif damage == "config":
        first["balanced"]["parameters"]["kernel_size"] = 9
    elif damage == "role":
        first.pop("ssim")
    else:
        frozen["conditions"].append(frozen["conditions"][0])
    with pytest.raises(ValueError):
        ev.build_plan(CONFIG, frozen, GRID)


@pytest.mark.parametrize("target", ["original", "snapshot"])
def test_frozen_copies_match_byte_for_byte(tmp_path, target):
    out = tmp_path / "out"
    for name, snapshot in ev.SNAPSHOTS.items():
        source, copy = tmp_path / name, out / "config" / snapshot
        for path in (source, copy):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT / name).read_bytes())
    study = ev.Study(tmp_path, out, CONFIG, PLAN, [], {"sha256": ev.input_hashes(tmp_path)})
    ev.verify_snapshots(study)
    (source if target == "original" else copy).write_bytes(b"changed")
    with pytest.raises(ValueError):
        ev.verify_snapshots(study)


def tiny_study(root, count=4):
    samples = []
    for sub in ("checkpoints/quality", "checkpoints/benchmark", "checkpoints/inputs", "logs", "metrics"):
        (root / sub).mkdir(parents=True)
    for i in range(count):
        path = root / f"sample{i}.png"
        array = np.random.default_rng(i).integers(0, 256, (17, 20, 3), np.uint8)
        cv2.imencode(".png", array)[1].tofile(path)
        samples.append({"relative_path": path.name, "filename": path.name, "image_id": f"sample{i}",
                        "class_name": "test", "width": 20, "height": 17,
                        "file_sha256": ev.digest(path.read_bytes())})
    return ev.Study(root, root, CONFIG, PLAN, samples, {"signature": "unit-test"})


def test_input_reuse_and_noisy_score(tmp_path, monkeypatch):
    study = tiny_study(tmp_path, 1)
    sample = study.samples[0]
    calls, draws = [], []
    apply, draw = opt.apply_filter, ev.generate_noisy_image

    def collect(image, *args):
        assert not image.flags.writeable
        calls.append(image)
        return apply(image, *args)

    def generate(*args):
        result = draw(*args)
        draws.append(result)
        return result

    monkeypatch.setattr(opt, "apply_filter", collect)
    monkeypatch.setattr(ev, "generate_noisy_image", generate)
    rows, arrays, _, _ = ev.scan_image(tmp_path, sample, CONFIG, PLAN)
    assert len(rows) == len({r["unique_result_id"] for r in rows}) == 74
    assert len(calls) == 64 and len(draws) == len(arrays) == 10
    original = ev.load_original(tmp_path, sample)
    start = 0
    for i, (key, settings) in enumerate(PLAN.items()):
        stop = start + len(settings)
        assert all(a is draws[i] for a in calls[start:stop])
        start = stop
        ref = next(r for r in rows if (r["noise_type"], r["noise_level"]) == key
                   and r["filter_name"] == "noisy")
        assert ref["seed"] == str(ev.noise_seed(42, sample["image_id"], *key))
        assert all(ref[k] == 0 for k in ev.exp.IMPROVEMENTS)
        for field, score in calculate_quality_metrics(original, arrays[i], CONFIG["metrics"]).items():
            assert ref[field] == score
    (tmp_path / sample["filename"]).write_bytes(b"invalid")
    with pytest.raises(ValueError):
        ev.load_original(tmp_path, sample)


def save_tiny(study, sample):
    rows, arrays, _, _ = ev.scan_image(study.root, sample, CONFIG, PLAN)
    ev.save_records(study, "quality", sample, rows)
    np.save(ev.checkpoint_path(study, "inputs", sample), arrays)
    return rows, arrays


@pytest.mark.parametrize("problem", ["truncated", "changed", "short", "duplicate", "seed", "field"])
def test_checkpoint_recovery_and_fingerprint(tmp_path, problem):
    study = tiny_study(tmp_path, 1)
    sample = study.samples[0]
    rows, _ = save_tiny(study, sample)
    assert ev.load_records(study, "quality", sample) == rows
    if problem == "short":
        rows.pop()
    elif problem == "duplicate":
        rows[0] = rows[1]
    elif problem == "seed":
        rows[0]["seed"] = "0"
    elif problem == "field":
        rows[0].pop("ssim")
    ev.save_records(study, "quality", sample, rows)
    if problem == "truncated":
        ev.checkpoint_path(study, "quality", sample).write_bytes(b"{")
    if problem == "changed":
        study.manifest["signature"] = "new"
    assert ev.load_records(study, "quality", sample) is None


def test_replay_on_cache_damage(tmp_path):
    study = tiny_study(tmp_path, 1)
    sample = study.samples[0]
    rows, arrays = save_tiny(study, sample)
    cached, hashes, replay = bench.checked_inputs(study, sample)
    assert not replay and not cached.flags.writeable
    np.testing.assert_array_equal(cached, arrays)
    ev.checkpoint_path(study, "inputs", sample).write_bytes(b"damaged")
    restored, digests, replay = bench.checked_inputs(study, sample)
    assert replay and digests == hashes
    np.testing.assert_array_equal(arrays, restored)
    for row in rows:
        row["noisy_sha256"] = "a"*64
    ev.save_records(study, "quality", sample, rows)
    with pytest.raises(ValueError):
        bench.checked_inputs(study, sample)


def controlled_measure(call, shape, repetitions):
    assert repetitions == 5
    times = [1., 2., 3., 4., 80.]
    return call(), {**{f"time_run_{i}_ms": t for i, t in enumerate(times, 1)},
                    "time_median_ms": 3., "time_mean_ms": np.mean(times),
                    "time_std_ms": np.std(times), "time_min_ms": 1., "time_max_ms": 80.,
                    "time_ms_per_megapixel": 3e6/(shape[0]*shape[1])}


@pytest.fixture(scope="module")
def small_results(tmp_path_factory):
    study = tiny_study(tmp_path_factory.mktemp("results"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench.exp, "_measure_filter", controlled_measure)
        for i, sample in enumerate(study.samples):
            save_tiny(study, sample)
            arrays, hashes, _ = bench.checked_inputs(study, sample)
            rows = bench.benchmark_image(study, sample, i, arrays, hashes, 1)
            ev.save_records(study, "benchmark", sample, rows)
    return study, report.assemble(study)


def test_resume_does_not_repeat_work(tmp_path, monkeypatch):
    study = tiny_study(tmp_path, 2)
    for sample in study.samples:
        save_tiny(study, sample)
    ev.exp.write_json(tmp_path / "logs/quality.json", {"completed": 2})
    monkeypatch.setattr(ev, "ProcessPoolExecutor", lambda **kw: pytest.fail("Tekrarlı tarama"))
    assert ev.run_quality(study)["completed"] == 2
    import run_metrics_validation
    monkeypatch.setattr(run_metrics_validation, "save_environment",
                        lambda folder, settings: ev.exp.write_json(folder / "benchmark_environment.json", {}))
    monkeypatch.setattr(bench.exp, "_measure_filter", controlled_measure)
    result = bench.run_benchmark(study)
    assert result["initial_warmups"] == 72 and result["additional_warmups"] == 0
    assert bench.run_benchmark(study) == result
    ev.checkpoint_path(study, "benchmark", study.samples[0]).write_bytes(b"truncated")
    second = bench.run_benchmark(study)
    assert second["additional_warmups"] == 72
    assert second["sessions"][-1]["images"] == second["sessions"][-1]["resumed_images"] == 1


def test_unique_records_expansion_and_raw_timings(small_results):
    study, tables = small_results
    counts = report.validate_tables(study, *tables)
    assert counts["images"] == 4 and counts["noise_conditions"] == 40
    assert counts["unique_quality"] == 296 and counts["method_rows"] == 520
    assert counts["timing_measurements"] == 1280
    unique, methods, timing = tables
    assert timing.time_max_ms.eq(80).all()
    assert len(methods[methods.filter_name == "noisy"]) == 40
    assert methods.groupby(report.UID).psnr_db.nunique().eq(1).all()
    assert methods.groupby(report.UID).time_median_ms.nunique().max() == 1
    for name, table in zip(report.RAW_FILES, tables):
        report.save_table(study.root / f"{name}.csv", table)
    assert report.validate_tables(study, *report.read_tables(study.root)) == counts


@pytest.mark.parametrize("issue", ["missing", "duplicate", "timing", "quality", "uid", "role", "hash"])
def test_invalid_event_links(small_results, issue):
    study, tables = small_results
    unique, methods, timing = (t.copy() for t in tables)
    if issue == "missing":
        methods = methods.iloc[1:]
    elif issue == "duplicate":
        unique = pd.concat([unique, unique.iloc[[0]]])
    elif issue == "timing":
        timing.loc[0, "time_run_1_ms"] = 100
    elif issue == "quality":
        unique.loc[0, "psnr_db"] += 0.1
    elif issue == "uid":
        methods.loc[0, report.UID] = methods.loc[1, report.UID]
    elif issue == "role":
        methods.loc[1, "selection_criterion"] = "unknown"
    elif issue == "hash":
        timing.loc[0, "noisy_sha256"] = "x"
    with pytest.raises(ValueError):
        report.validate_tables(study, unique, methods, timing)


def test_summary_and_pilot_differences(small_results):
    study, (unique, methods, _) = small_results
    tables = report.derived_tables(replace(study, root=ROOT), unique, methods)
    report.validate_summaries(study, tables)
    levels = tables["evaluation_noise_level_summary"]
    assert len(levels) == 130
    assert tables["evaluation_filter_summary"].sample_count.eq(4).all()
    assert tables["evaluation_baseline_vs_optimized"].processing_time_ratio.eq(1).all()
    diff = tables["pilot_vs_evaluation"]
    np.testing.assert_allclose(diff.psnr_difference_db, diff.evaluation_mean_psnr_db-diff.pilot_mean_psnr_db)
    np.testing.assert_allclose(diff.ssim_difference, diff.evaluation_mean_ssim-diff.pilot_mean_ssim)
    assert (diff.psnr_difference_db < 0).any()
    assert tables["evaluation_negative_improvements"][report.UID].is_unique
    assert tables["evaluation_metric_disagreement"][report.UID].is_unique
    group = levels.iloc[0]
    source = methods[(methods.method == group.method) & (methods.noise_type == group.noise_type)
                     & (methods.noise_level == group.noise_level)]
    assert group.std_psnr_db == pytest.approx(source.psnr_db.std(ddof=1))
    assert group.q3_ssim == pytest.approx(source.ssim.quantile(0.75))


def test_evaluation_summaries():
    verify_compact_files(OUTPUT)
    metrics = OUTPUT / "metrics"
    summary = ev.read_json(metrics / "evaluation_summary.json")
    manifest = ev.read_json(OUTPUT / "config/experiment_manifest.json")
    integrity = ev.read_json(metrics / "data_integrity_report.json")
    assert summary["status"] == "complete" and summary["signature"] == manifest["signature"]
    assert integrity["passed"] and not integrity["errors"]
    assert summary["counts"] == integrity["counts"]
    assert summary["counts"]["images"] == 1994
    assert summary["counts"]["method_rows"] == 259220
    assert summary["counts"]["timing_measurements"] == 638080
    assert manifest["inputs"]["partitions"]["pixel_overlap"] == 0
    ev.verify_snapshots(ev.Study(ROOT, OUTPUT, CONFIG, PLAN, [], manifest))
    for name, size in {"evaluation_filter_summary": 26, "evaluation_noise_level_summary": 130,
                       "evaluation_class_summary": 2730, "evaluation_baseline_vs_optimized": 90,
                       "evaluation_best_methods": 60, "pilot_vs_evaluation": 90}.items():
        path = metrics / f"{name}.csv"
        assert ev.digest(path.read_bytes()) == integrity["file_sha256"]["metrics/" + path.name]
        assert len(pd.read_csv(path)) == size == summary["table_sizes"][name]
    data = pd.read_csv(metrics / "evaluation_noise_level_summary.csv")
    selected = data[data.selection_criterion == "balanced"]
    assert len(selected) == 30 and selected.sample_count.eq(1994).all()
    assert np.isfinite(selected[["mean_psnr_db", "mean_ssim"]]).all().all()
    assert not selected.duplicated(["noise_type", "noise_level", "filter_name"]).any()


def test_real_evaluation():
    """Kayıtlı büyük deneyde yeniden görüntü işleme veya süre ölçümü yapmaz."""
    metrics = OUTPUT / "metrics"
    require_full_tables(metrics, [
        "evaluation_unique_quality.csv", "evaluation_quality_metrics.csv", "evaluation_timing.csv",
        "evaluation_negative_improvements.csv", "evaluation_metric_disagreement.csv",
    ])
    manifest = ev.read_json(OUTPUT / "config/experiment_manifest.json")
    summary = ev.read_json(metrics / "evaluation_summary.json")
    integrity = ev.read_json(metrics / "data_integrity_report.json")
    assert summary["status"] == "complete" and summary["signature"] == manifest["signature"]
    assert integrity["passed"] and not integrity["errors"]
    assert manifest["inputs"]["partitions"]["pixel_overlap"] == 0
    samples = pd.read_csv(ROOT / "data/samples/evaluation_samples.csv")
    sizes = pd.read_csv(ROOT / "results/metrics/dataset_inventory.csv")[["image_id", "width", "height"]]
    study = ev.Study(ROOT, OUTPUT, CONFIG, PLAN,
                     samples.merge(sizes, validate="one_to_one").to_dict("records"), manifest)
    ev.verify_snapshots(study)
    assert ev.completed_result(study) == summary
    unique, methods, timings = report.read_tables(metrics)
    counts = report.validate_tables(study, unique, methods, timings)
    assert counts == summary["counts"] == integrity["counts"] == {
        "images": 1994, "classes": 21, "noise_conditions": 19940, "method_rows": 259220,
        "filtered_method_rows": 239280, "unique_quality": 147556, "unique_filtered": 127616,
        "condition_parameter_pairs": 64, "filter_configurations": 24, "timing_measurements": 638080}
    assert summary["benchmark"]["initial_warmups"] == 72
    sessions = summary["benchmark"]["sessions"]
    assert summary["benchmark"]["additional_warmups"] == 72*(len(sessions)-1)
    assert set(timings.session).issubset({s["id"] for s in sessions})
    for session in sessions:
        assert len(session["warmups_by_parameter"]) == 24
        assert set(session["warmups_by_parameter"].values()) == {3}
        env = session["environment"]
        assert env["opencv_threads"] == 1 and not env["use_opencl"] and env["search_pool_closed"]
    for filename, expected in integrity["file_sha256"].items():
        assert ev.digest((OUTPUT / filename).read_bytes()) == expected
    tables = report.derived_tables(study, unique, methods)
    report.validate_summaries(study, tables)
    assert len(tables["evaluation_noise_level_summary"]) == 130
    assert len(tables["evaluation_class_summary"]) == 2730
    for name, table in tables.items():
        types = {k: "Int64" for k in table if str(table[k].dtype) == "Int64"}
        actual = pd.read_csv(metrics / f"{name}.csv", dtype={"seed": str, **types})
        assert len(actual) == summary["table_sizes"][name] == len(table)
        pd.testing.assert_frame_equal(actual, table.reset_index(drop=True),
                                      check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-12)
    assert len(summary["figures"]) == 12
    assert all((OUTPUT / "figures" / name).exists() for name in summary["figures"])
