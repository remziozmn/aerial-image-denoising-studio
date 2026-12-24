"""Aşama 6 akışını küçük dizilerle, hazırsa gerçek sonuçları da dosyadan sınar."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from run_pilot_experiments import save_csv
from src import analysis as a
from src import experiments as e
from src.noise import generate_noisy_image, noise_seed


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/experiment_config.json").read_text(encoding="utf-8"))
OUTPUT = ROOT / "results/pilot" / e.BASELINE_ID
METRICS = OUTPUT / "metrics"


def make_samples(folder):
    rows, refs = [], {}
    generator = np.random.default_rng(6)
    for i in range(3):
        name = f"test{i}"
        image = generator.integers(0, 256, size=(13, 15, 3), dtype=np.uint8)
        cv2.imencode(".png", image[:, :, ::-1])[1].tofile(folder / f"{name}.png")
        rows.append({"image_id": name, "filename": f"{name}.png", "class_name": "test",
                     "relative_path": f"{name}.png", "width": 15, "height": 13})
        for kind, levels in e.noise_levels(CONFIG).items():
            for level in levels:
                key = (name, kind, level)
                array = generate_noisy_image(image, *key, CONFIG)
                refs[key] = noise_seed(42, *key), hashlib.sha256(array.tobytes()).hexdigest()
    return pd.DataFrame(rows), refs


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pilot")
    pilot, refs = make_samples(folder)
    quality, timing, checks = e.run_pilot_experiments(folder, CONFIG, pilot, refs, folder/"checkpoints")
    return quality, timing, checks, pilot, refs


def test_single_input_per_condition_and_checkpoint(tmp_path, monkeypatch):
    pilot, refs = make_samples(tmp_path)
    draws, calls, reads = [], [], []
    prepare, read = e.prepare_filter, e.read_image

    def image_reader(path):
        reads.append(path.name)
        return read(path)

    def draw(*args, **kwargs):
        draws.append(generate_noisy_image(*args, **kwargs))
        return draws[-1]

    def record(image, method, params):
        call = prepare(image, method, params)
        assert not image.flags.writeable

        def invoke():
            calls.append((image, method))
            return call()

        return invoke

    monkeypatch.setattr(e, "read_image", image_reader)
    monkeypatch.setattr(e, "prepare_filter", record)
    monkeypatch.setattr(e, "generate_noisy_image", draw)
    dest = tmp_path / "checkpoint"
    q, t, checks = e.run_pilot_experiments(tmp_path, CONFIG, pilot, refs, dest)
    assert reads == pilot.filename.tolist()
    assert len(draws) == 30 and len(calls) == 459
    assert checks["warmups_by_filter"] == dict.fromkeys(e.FILTER_NAMES, 3)
    for i, source in enumerate(draws):
        group = calls[9+15*i:9+15*(i+1)]
        assert all(array is source for array, _ in group)
        assert {method for _, method in group} == set(e.FILTER_NAMES)
        assert [method for _, method in group[::5]] == t.method.iloc[3*i:3*i+3].tolist()
    assert len(q) == 120 and len(t) == 90
    assert t.groupby(["noise_type", "noise_level", "method", "order_position"]).size().eq(1).all()
    assert len(list(dest.glob("*.json"))) == 3
    saved = json.loads((dest / "test0.json").read_text())
    assert len(saved["quality"]) == 40 and len(saved["timing"]) == 30
    assert saved["quality"][0]["seed"] == q.seed.iloc[0]


def test_interrupted_run_keeps_completed_images(tmp_path):
    pilot, refs = make_samples(tmp_path)
    previous = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    refs["test1", "gaussian", 5] = (0, "bad")
    folder = tmp_path / "checkpoint"
    with pytest.raises(ValueError, match="eşleşmeyen"):
        e.run_pilot_experiments(tmp_path, CONFIG, pilot, refs, folder)
    assert [p.name for p in folder.iterdir()] == ["test0.json"]
    assert previous == (cv2.getNumThreads(), cv2.ocl.useOpenCL())


def test_reference_and_improvements(small):
    q, t, checks, p, refs = small
    counts = e.validate_pilot_results(q, t, p, CONFIG, refs)
    assert counts["timing_measurements"] == 450 and checks["psnr_opencv_matches"] == 120
    for key, group in q.groupby(e.CONDITION):
        baseline = group[group.method == "noisy"].iloc[0]
        assert baseline.seed == str(refs[key][0])
        assert group.seed.nunique() == 1 and len(group) == 4
        for row in group.itertuples():
            assert row.delta_psnr_db == pytest.approx(row.psnr_db - baseline.psnr_db)
            assert row.delta_ssim == pytest.approx(row.ssim - baseline.ssim)
            assert row.mse_reduction == pytest.approx(baseline.mse - row.mse)
            assert row.mse_reduction_percent == pytest.approx(100 * row.mse_reduction / baseline.mse)


@pytest.mark.parametrize("issue", ["missing", "duplicate", "missing_time", "seed", "delta",
                                  "raw_time", "position", "baseline"])
def test_reject_invalid_results(small, issue):
    quality, timing, _, p, refs = small
    q, t = quality.copy(), timing.copy()
    if issue == "missing":
        q = q.iloc[:-1]
    elif issue == "duplicate":
        q = pd.concat([q, q.iloc[:1]])
    elif issue == "missing_time":
        t = t.iloc[1:]
    elif issue == "seed":
        q.loc[1, "seed"] = q.loc[5, "seed"]
    elif issue == "delta":
        q.loc[1, "delta_ssim"] += 0.1
    elif issue == "raw_time":
        t.loc[1, "time_run_3_ms"] = np.nan
    elif issue == "position":
        t.loc[1, "order_position"] = 1
    else:
        q.loc[0, "mse"] += 1
    with pytest.raises(ValueError):
        e.validate_pilot_results(q, t, p, CONFIG, refs)


def test_pilot_summary_and_rates(small):
    q, _, _, _, _ = small
    tables = a.pilot_tables(q)
    levels = tables["pilot_noise_level_summary"]
    assert len(levels) == len(tables["pilot_class_summary"]) == 40
    assert len(tables["pilot_filter_summary"]) == 6
    for row in levels.itertuples():
        group = q[(q.noise_type == row.noise_type) & (q.noise_level == row.noise_level)
                  & (q.method == row.method)]
        assert row.sample_count == 3
        assert row.mean_psnr_db == pytest.approx(np.mean(group.psnr_db))
        assert row.std_ssim == pytest.approx(np.std(group.ssim, ddof=1))
        assert row.q1_psnr_db == pytest.approx(np.quantile(group.psnr_db, 0.25))
        if row.method == "noisy":
            assert pd.isna(row.psnr_improvement_rate) and pd.isna(row.median_time_ms)
        else:
            assert row.psnr_improvement_rate == pytest.approx((group.delta_psnr_db > 1e-12).mean())
            assert row.median_time_ms == pytest.approx(np.median(group.time_median_ms))
            assert row.std_time_ms == pytest.approx(np.std(group.time_median_ms, ddof=1))


def test_five_change_categories_exclude_noisy():
    q = pd.DataFrame({"method": ["median"]*6 + ["noisy"], "delta_psnr_db": [1,-1,1,-1,0,1e-13,0],
                      "delta_ssim": [1,-1,-1,1,-1e-13,-1,0]})
    classified = a.classify_improvements(q)
    assert classified.change_category.tolist() == [*a.CHANGE_LABELS, a.CHANGE_LABELS[-1]]
    assert classified.metric_disagreement.sum() == 2
    assert (classified.psnr_degraded | classified.ssim_degraded).sum() == 4


def test_ties_and_no_filter_option(small):
    q = small[0].copy()
    q["psnr_db"] = 25.0
    q.loc[q.method == "noisy", "ssim"] = 1.0
    best = a.pilot_tables(q)["pilot_best_methods"]
    assert best[best.scope == "image"].best_ssim_methods.eq("noisy").all()
    assert best[best.scope == "image"].best_psnr_methods.eq("bilateral|gaussian|median|noisy").all()
    assert best[best.scope == "noise_level"].best_psnr_methods.eq("bilateral|gaussian|median").all()


def test_csv_replacement_and_prior_results(tmp_path, small):
    previous = tmp_path / "metrics/quality_metrics_validation.csv"
    previous.parent.mkdir()
    previous.write_bytes(b"prior data")
    dest = tmp_path / "pilot/baseline_v1/metrics"
    dest.mkdir(parents=True)
    for _ in range(2):
        save_csv(dest, "pilot_quality_metrics", small[0])
    table = pd.read_csv(dest / "pilot_quality_metrics.csv", dtype={"seed": str})
    assert len(table) == 120 and not table.duplicated(e.METHOD_KEY).any()
    assert previous.read_bytes() == b"prior data"


def test_cross_validation_precision_and_timing(tmp_path):
    rows = []
    for i, filename in enumerate(e.EXAMPLES.values()):
        for kind, level in e.VALIDATION_LEVELS.items():
            for method in ("noisy", *e.FILTER_NAMES):
                rows.append({"image_id": str(i), "filename": filename, "method": method,
                             "noise_type": kind, "noise_level": level, "seed": str(2**63+1),
                             "filter_parameters": "{}", "mse": 100, "ssim": 0.8, "psnr_db": 28.1,
                             **dict.fromkeys(e.IMPROVEMENTS, 0.0), "time_median_ms": 0.1})
    q = pd.DataFrame(rows)
    path = tmp_path / "previous.csv"
    q.to_csv(path, index=False)
    q["time_median_ms"] = 999
    q.loc[0, "ssim"] += 1e-12
    assert e.cross_validate_stage5(q, path)["passed"]
    q.loc[0, "seed"] = str(2**63)
    assert not e.cross_validate_stage5(q, path)["passed"]
    q.loc[0, "seed"] = str(2**63+1)
    q.loc[0, "psnr_db"] -= 0.001
    assert not e.cross_validate_stage5(q, path)["passed"]
    assert not e.cross_validate_stage5(q.iloc[1:], path)["passed"]


@pytest.mark.skipif(not (ROOT / "results/metrics/quality_summary.json").exists(),
                    reason="Önceki aşama kayıtları bulunamadı.")
def test_real_manifest_integrity():
    pilot, refs = e.load_pilot_baseline(ROOT, CONFIG)
    assert len(pilot) == pilot.image_id.nunique() == 105
    assert pilot.class_name.nunique() == 21 and pilot.class_name.value_counts().eq(5).all()
    assert len(refs) == len(set(refs)) == 1050


@pytest.mark.skipif(not (METRICS / "pilot_summary.json").exists(), reason="Pilot henüz çalıştırılmadı.")
def test_persisted_pilot_results():
    pilot, refs = e.load_pilot_baseline(ROOT, CONFIG)
    q, t = [pd.read_csv(METRICS / name, dtype={"seed": str}, keep_default_na=False,
                        na_values={"time_median_ms": [""], "time_ms_per_megapixel": [""]})
            for name in ["pilot_quality_metrics.csv", "pilot_timing.csv"]]
    counts = e.validate_pilot_results(q, t, pilot, CONFIG, refs)
    summary = json.loads((METRICS / "pilot_summary.json").read_text())
    assert summary["status"] == "complete" and not summary["errors"]
    assert summary["counts"] == {**counts, "warmup_calls": 9}
    assert len(q) == 4200 and len(t) == 3150 and counts["timing_measurements"] == 15750
    assert counts["noisy_images"] == 1050 and not q.duplicated(e.METHOD_KEY).any()
    assert q.groupby(a.LEVEL_KEYS).size().eq(420).all()
    assert t.groupby("method").size().eq(1050).all()
    assert e.cross_validate_stage5(q, ROOT / "results/metrics/quality_metrics_validation.csv")["passed"]
    cross = json.loads((METRICS / "cross_validation_stage5.json").read_text())
    assert cross["passed"] and cross["matched_rows"] == 40
    tables = a.pilot_tables(q)
    assert summary["observations"] == a.pilot_observations(q, tables["pilot_best_methods"])
    for name, expected in tables.items():
        # Gürültülü referansların boş başarı sayıları nullable tamsayı olarak okunur.
        types = {field: "Int64" for field in expected if field.endswith("_count")}
        saved = pd.read_csv(METRICS / f"{name}.csv", dtype={"seed": str, **types})
        assert len(saved) == summary["rows"][name]
        pd.testing.assert_frame_equal(saved, expected.reset_index(drop=True), check_dtype=False,
                                      check_exact=False, rtol=1e-11, atol=1e-11)
    assert len(summary["figures"]) == 15
    assert all((OUTPUT / "figures" / name).is_file() for name in summary["figures"])
