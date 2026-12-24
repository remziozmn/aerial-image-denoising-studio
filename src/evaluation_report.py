"""Bağımsız sonuçların kimlik, kalite ve süre eşleşmelerini kontrol eder ve özetler."""

import json
from time import perf_counter

import numpy as np
import pandas as pd

from . import analysis, evaluation as ev, experiments as exp, optimization as opt
from .filters import FILTER_NAMES
from .noise import noise_seed
from .optimization_report import CRITERIA, save_table


LEVEL = opt.LEVEL
GROUP = opt.GROUP
ROLE = ["filter_name", "selection_criterion"]
METHOD = [*LEVEL, *ROLE]
KEY = [*LEVEL, "parameter_id"]
UID = "unique_result_id"
TIMES = ["time_median_ms", "time_ms_per_megapixel"]
IDENTITY = ["evaluation_id", "image_id", "filename", "class_name", "width", "height",
            *LEVEL, "seed", "repetition_index", "noisy_sha256", *ROLE,
            "parameter_id", "filter_parameters", UID]
RAW_FILES = ["evaluation_unique_quality", "evaluation_quality_metrics", "evaluation_timing"]


def role_map(plan):
    """Tekil sonuç ile görünen yöntem adı arasındaki eşleştirmeyi ayarlardan kurar."""
    rows = []
    for (kind, level), choices in plan.items():
        for p in [ev.Choice("noisy", "noisy", {}, ("noisy",)), *choices]:
            for role in p.roles:
                rows.append({"noise_type": kind, "noise_level": level,
                             "filter_name": p.filter_name, "selection_criterion": role,
                             "parameter_id": p.parameter_id,
                             "filter_parameters": json.dumps(p.parameters, sort_keys=True),
                             "method": "noisy" if role == "noisy" else f"{p.filter_name}_{role}"})
    mapping = pd.DataFrame(rows)
    if mapping.duplicated(METHOD).any():
        raise ValueError("Aynı yöntem birden fazla parametre kimliğine bağlanmış.")
    return mapping


def collect_phase(study, phase):
    """Bir seferde yalnızca bir görüntünün denetimli kayıtlarını açar."""
    frames, batch = [], []
    for sample in study.samples:
        rows = ev.load_records(study, phase, sample)
        if not rows:
            raise ValueError(f"Geçersiz ara kayıt: {phase}, {sample['image_id']}")
        for row in rows:
            row["image_id"] = sample["image_id"]
        batch.extend(rows)
        if len(batch) >= 5000:
            frames.append(pd.DataFrame(batch))
            batch = []
    if batch:
        frames.append(pd.DataFrame(batch))
    return pd.concat(frames, ignore_index=True)


def assemble(study):
    """Gerçek ölçümleri bir kez saklar. Yöntem tablosuna yalnızca rol bazında açar."""
    mapping = role_map(study.plan)
    shared = mapping.groupby([*KEY, "filter_name", "filter_parameters"], as_index=False,
                             sort=False).selection_criterion.agg("|".join)
    samples = pd.DataFrame(study.samples)[["image_id", "class_name", "filename", "width", "height"]]

    def enrich(phase):
        rows = collect_phase(study, phase)
        rows = rows.merge(samples, on="image_id", validate="many_to_one")
        rows = rows.merge(shared, on=[*KEY, "filter_name"], how="left", validate="many_to_one")
        return rows.assign(evaluation_id=ev.EVALUATION_ID, repetition_index=0)

    timing = enrich("benchmark")
    timing = timing[IDENTITY + ["session", "order_position", "family_position",
                                "within_filter_position", *ev.TIMING_FIELDS]]
    quality = enrich("quality").merge(timing[[UID, *TIMES]], on=UID, how="left", validate="one_to_one")
    quality = quality[IDENTITY + opt.MEASURES + TIMES]
    methods = quality.drop(columns="selection_criterion").merge(
        mapping[[*KEY, "selection_criterion", "method"]], on=KEY, how="left", validate="many_to_many")
    methods = methods[IDENTITY + ["method", *opt.MEASURES, *TIMES]]
    return quality, methods, timing


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right, label, tolerance=1e-10):
    if not np.allclose(left, right, rtol=0, atol=tolerance, equal_nan=True):
        raise ValueError(f"Sayısal doğrulama başarısız: {label}")


def validate_quality(study, unique):
    """Girdi, tohum, kimlik, PSNR ve gürültüye göre değişimleri yeniden denetler."""
    samples = pd.DataFrame(study.samples).set_index("image_id")
    require(set(unique.image_id) == set(samples.index), "Örneklem kimlikleri değişmiş.")
    require(unique[UID].is_unique and not unique.duplicated(["image_id", *KEY]).any(),
            "Mükerrer kalite kaydı.")
    require(unique.evaluation_id.eq(ev.EVALUATION_ID).all() and unique.repetition_index.eq(0).all(),
            "Deney kimliği veya tekrar indeksi değişmiş.")
    for field in ("filename", "class_name", "width", "height"):
        require(unique[field].eq(unique.image_id.map(samples[field])).all(), "Kimlik alanı hatalı.")
    noisy = unique[unique.filter_name == "noisy"]
    require(not noisy.duplicated(exp.CONDITION).any() and noisy[TIMES].isna().to_numpy().all(),
            "Referans satırları veya süreleri geçersiz.")
    require(set(noisy.groupby(LEVEL).groups) == set(study.plan)
            and noisy.groupby(LEVEL).size().eq(len(samples)).all()
            and noisy.seed.is_unique and noisy.noisy_sha256.is_unique, "Gürültü kapsamı eksik.")
    for row in noisy.itertuples():
        expected = noise_seed(study.config["random_seed"], row.image_id, row.noise_type, row.noise_level)
        require(row.seed == str(expected), "Tohum hassasiyeti kaybolmuş.")
    for row in unique[["image_id", *KEY, UID]].itertuples(index=False, name=None):
        image_id, kind, level, pid, uid = row
        require(ev.result_id(image_id, (kind, level), pid) == uid, "Sonuç kimliği yanlış.")
    require(np.isfinite(unique[opt.MEASURES].to_numpy()).all() and unique.mse.gt(0).all()
            and unique.ssim.between(-1, 1).all(), "Geçersiz kalite değeri.")
    ref = noisy.set_index(exp.CONDITION).reindex(pd.MultiIndex.from_frame(unique[exp.CONDITION]))
    for field in ("seed", "noisy_sha256"):
        require(np.array_equal(unique[field], ref[field]), "Gürültülü girdiler farklı.")
    close(unique.psnr_db, 10*np.log10(255**2/unique.mse), "PSNR")
    for metric in ("psnr_db", "ssim"):
        close(unique["delta_"+metric], unique[metric].to_numpy()-ref[metric].to_numpy(), metric)
    reduction = ref.mse.to_numpy()-unique.mse.to_numpy()
    close(unique.mse_reduction, reduction, "MSE")
    close(unique.mse_reduction_percent, 100*reduction/ref.mse.to_numpy(), "MSE yüzdesi")


def validate_roles(study, unique, methods):
    """Tüm rol satırlarını ayarları ve başvurdukları tekil ölçüm ile karşılaştırır."""
    mapping = role_map(study.plan)
    require(len(methods) == len(study.samples)*len(mapping)
            and not methods.duplicated(["image_id", *METHOD]).any()
            and methods.groupby(exp.CONDITION).size().eq(13).all(), "Eksik veya mükerrer yöntem.")
    expected = mapping.set_index(METHOD).reindex(pd.MultiIndex.from_frame(methods[METHOD]))
    for field in ("parameter_id", "filter_parameters", "method"):
        require(np.array_equal(methods[field], expected[field]), f"Yanlış parametre bağı: {field}")
    shared = mapping.groupby(KEY, sort=False).selection_criterion.agg("|".join)
    roles = shared.reindex(pd.MultiIndex.from_frame(unique[KEY]))
    require(np.array_equal(unique.selection_criterion, roles) and set(methods[UID]) == set(unique[UID]),
            "Tekil kayıt veya ortak rol eksik.")
    actual = unique.set_index(UID).reindex(methods[UID])
    for field in set(IDENTITY) - {"selection_criterion", UID}:
        require(np.array_equal(actual[field], methods[field]), f"Yöntem bağlantısı farklı: {field}")
    close(actual[opt.MEASURES + TIMES], methods[opt.MEASURES + TIMES], "Rol puanları ve süreleri")


def validate_times(study, unique, timing):
    """Ham süreleri ve görüntü başına eşleşmeyi bağımsız olarak yeniden hesaplar."""
    filters = unique[unique.filter_name != "noisy"]
    require(timing[UID].is_unique and set(timing[UID]) == set(filters[UID]),
            "Eksik veya tekrarlı ölçüm.")
    aligned = filters.set_index(UID).reindex(timing[UID])
    for field in set(IDENTITY) - {UID}:
        require(np.array_equal(aligned[field], timing[field]), f"Süre kimliği farklı: {field}")
    close(aligned[TIMES], timing[TIMES], "Bağlı süreler")
    reps = study.config["benchmark"]["timing_repetitions"]
    values = timing[[f"time_run_{i+1}_ms" for i in range(reps)]].to_numpy()
    require(np.isfinite(values).all() and (values >= 0).all(), "Ham süreler geçersiz.")
    for field, fn in [("mean", np.mean), ("median", np.median), ("std", np.std),
                      ("min", np.min), ("max", np.max)]:
        close(timing[f"time_{field}_ms"], fn(values, axis=1), field)
    close(timing.time_ms_per_megapixel, timing.time_median_ms*1e6/(timing.width*timing.height),
          "Megapiksel başına süre")
    require(not timing.duplicated([*exp.CONDITION, "order_position"]).any()
            and not timing.duplicated([*exp.CONDITION, "filter_name", "within_filter_position"]).any(),
            "Yinelenen sıra numarası.")
    positions = timing.groupby([*KEY, "family_position"]).size()
    low, remainder = divmod(len(study.samples), len(FILTER_NAMES))
    require(set(timing.family_position) <= {1, 2, 3} and positions.between(low, low+bool(remainder)).all(),
            "Filtre sıraları dengesiz.")
    return values.size


def validate_tables(study, unique, methods, timing):
    validate_quality(study, unique)
    validate_roles(study, unique, methods)
    measurements = validate_times(study, unique, timing)
    return {"images": int(unique.image_id.nunique()), "classes": int(unique.class_name.nunique()),
            "noise_conditions": len(unique[unique.filter_name == "noisy"]),
            "method_rows": len(methods), "filtered_method_rows": int((methods.filter_name != "noisy").sum()),
            "unique_quality": len(unique), "unique_filtered": len(timing),
            "condition_parameter_pairs": len(timing.drop_duplicates(KEY)),
            "filter_configurations": int(timing.parameter_id.nunique()),
            "timing_measurements": int(measurements)}


def read_tables(metrics):
    return tuple(pd.read_csv(metrics / f"{name}.csv", dtype={"seed": str}) for name in RAW_FILES)


def classify(table):
    """Kayıpları ve ters yönlü değişimleri önceki eşikle belirler."""
    result = analysis.classify_improvements(table)
    result["degraded"] = result.psnr_degraded | result.ssim_degraded
    result["both_degraded"] = result.psnr_degraded & result.ssim_degraded
    return result


def statistics(table, filtered, keys):
    summary = analysis.pilot_statistics(table, filtered, keys)
    rates = filtered.groupby(keys).agg(degradation_rate=("degraded", "mean"),
                                       joint_degradation_rate=("both_degraded", "mean"))
    return summary.join(rates, on=keys, validate="one_to_one")


def summaries(methods):
    """Koşulları ayrı, toplu sonuçları ise önce görüntü içinde ortalayarak özetler."""
    filtered = classify(methods)
    keys = [*METHOD, "method", "parameter_id", "filter_parameters"]
    levels = statistics(methods, filtered, keys)
    classes = statistics(methods, filtered, ["class_name", *keys])
    # Beş seviye aynı fotoğrafa aittir. Örnek sayısı fotoğraf sayısıdır.
    overall = ["noise_type", *ROLE, "method"]
    by_image = methods.groupby([*overall, "image_id"], as_index=False)[opt.MEASURES + TIMES].mean()
    filters = statistics(by_image, classify(by_image), overall)
    filters["levels_per_image"] = methods.groupby("noise_type").noise_level.nunique().reindex(
        filters.noise_type).to_numpy()
    return levels, filters, classes


def paired_comparisons(methods):
    """Eşleştirmeyi görüntü, filtre ve gürültü anahtarlarında birebir doğrular."""
    fixed = methods[methods.selection_criterion == "baseline"]
    keys = ["image_id", *GROUP]
    fields = ["parameter_id", "filter_parameters", "mse", "psnr_db", "ssim", "time_median_ms"]
    tables = []
    for criterion in CRITERIA:
        chosen = methods[methods.selection_criterion == criterion]
        pairs = fixed[keys+fields].merge(chosen[keys+fields], on=keys, how="outer",
                                          validate="one_to_one", suffixes=("_base", "_opt"))
        require(len(pairs) == len(fixed) and not pairs.isna().any().any(), "Eşleştirme eksik.")
        pairs["psnr_gain_db"] = pairs.psnr_db_opt - pairs.psnr_db_base
        pairs["ssim_gain"] = pairs.ssim_opt - pairs.ssim_base
        pairs["mse_reduction"] = pairs.mse_base - pairs.mse_opt
        tol = analysis.CHANGE_TOLERANCE
        pairs["any_loss"] = (pairs.psnr_gain_db < -tol) | (pairs.ssim_gain < -tol)
        pairs["both_improved"] = (pairs.psnr_gain_db > tol) & (pairs.ssim_gain > tol)
        table = pairs.groupby(GROUP, as_index=False).agg(
            sample_count=("image_id", "nunique"), baseline_parameter_id=("parameter_id_base", "first"),
            optimized_parameter_id=("parameter_id_opt", "first"),
            baseline_parameters=("filter_parameters_base", "first"),
            optimized_parameters=("filter_parameters_opt", "first"),
            baseline_psnr_db=("psnr_db_base", "mean"), optimized_psnr_db=("psnr_db_opt", "mean"),
            psnr_gain_db=("psnr_gain_db", "mean"), baseline_ssim=("ssim_base", "mean"),
            optimized_ssim=("ssim_opt", "mean"), ssim_gain=("ssim_gain", "mean"),
            baseline_mse=("mse_base", "mean"), optimized_mse=("mse_opt", "mean"),
            mse_reduction_over_baseline=("mse_reduction", "mean"),
            baseline_median_time_ms=("time_median_ms_base", "median"),
            optimized_median_time_ms=("time_median_ms_opt", "median"),
            any_loss_count=("any_loss", "sum"), both_improved_count=("both_improved", "sum"))
        table["processing_time_ratio"] = table.optimized_median_time_ms / table.baseline_median_time_ms
        table["time_change_ms"] = table.optimized_median_time_ms - table.baseline_median_time_ms
        table["selection_criterion"] = criterion
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def pilot_comparisons(levels, pilot):
    """Aynı sabit seçimi iki farklı örneklemde eşleştirir. Fark bağımsız eksi pilottur."""
    subset = levels[levels.selection_criterion.isin(CRITERIA)]
    keys = [*METHOD, "parameter_id"]
    left = subset[keys + ["sample_count", "mean_psnr_db", "mean_ssim"]].rename(columns={
        "sample_count": "evaluation_count", "mean_psnr_db": "evaluation_mean_psnr_db",
        "mean_ssim": "evaluation_mean_ssim"})
    right = pilot.rename(columns={"criterion": "selection_criterion",
                                 "optimized_parameter_id": "parameter_id",
                                 "optimized_psnr_db": "pilot_mean_psnr_db",
                                 "optimized_ssim": "pilot_mean_ssim"})
    paired = left.merge(right[keys+["pilot_mean_psnr_db", "pilot_mean_ssim"]],
                        on=keys, how="outer", validate="one_to_one")
    require(not paired.isna().any().any(), "Pilot ve değerlendirme parametreleri uyuşmuyor.")
    paired["pilot_count"] = 105
    paired["psnr_difference_db"] = paired.evaluation_mean_psnr_db - paired.pilot_mean_psnr_db
    paired["ssim_difference"] = paired.evaluation_mean_ssim - paired.pilot_mean_ssim
    return paired


def best_methods(levels):
    """Her koşulda eşit puanlı adayların tümünü ve paylaştıkları rolleri korur."""
    results = []
    for (kind, level), group in levels.groupby(LEVEL):
        for scope in ("baseline", *CRITERIA, "all_filters", "including_noisy"):
            if scope in ("all_filters", "including_noisy"):
                subset = group if scope == "including_noisy" else group[group.filter_name != "noisy"]
            else:
                subset = group[group.selection_criterion == scope]
            record = {"noise_type": kind, "noise_level": level, "scope": scope,
                      "distinct_candidates": subset.parameter_id.nunique()}
            for metric, field, highest in [("psnr", "mean_psnr_db", True),
                                           ("ssim", "mean_ssim", True),
                                           ("mse", "mean_mse", False),
                                           ("time", "median_time_ms", False)]:
                valid = subset.dropna(subset=[field])
                winners, value = analysis._winners(valid, field, highest)
                tied = valid[valid.method.isin(winners.split("|"))]
                record["best_"+metric+"_methods"] = winners
                record["best_"+metric+"_ids"] = "|".join(sorted(set(tied.parameter_id)))
                record["best_"+metric+"_filters"] = "|".join(sorted(set(tied.filter_name)))
                record[field] = value
            results.append(record)
    return pd.DataFrame(results)


def derived_tables(study, unique, methods):
    levels, filters, classes = summaries(methods)
    comparisons = paired_comparisons(methods)
    pilot = pd.read_csv(study.root / ev.PILOT_DIR / "baseline_vs_optimized.csv")
    differences = pilot_comparisons(levels, pilot)
    # Ortak sonuçları kayıp ve uyuşmazlık listelerinde yalnızca bir kez say.
    flagged = classify(unique.assign(method=unique.filter_name)).drop(columns="method")
    return {
        "evaluation_noise_level_summary": levels,
        "evaluation_filter_summary": filters,
        "evaluation_class_summary": classes,
        "evaluation_baseline_vs_optimized": comparisons,
        "evaluation_negative_improvements": flagged[flagged.degraded],
        "evaluation_metric_disagreement": flagged[flagged.metric_disagreement],
        "evaluation_best_methods": best_methods(levels),
        "pilot_vs_evaluation": differences,
    }


def validate_summaries(study, tables):
    levels, classes = [tables["evaluation_"+name+"_summary"] for name in ("noise_level", "class")]
    sizes = pd.DataFrame(study.samples).class_name.value_counts()
    require(len(levels) == len(role_map(study.plan)) and levels.sample_count.eq(len(study.samples)).all()
            and not levels.duplicated(METHOD).any(), "Düzey özetleri eksik.")
    require(len(classes) == len(levels)*len(sizes)
            and not classes.duplicated([*METHOD, "class_name"]).any()
            and classes.sample_count.eq(classes.class_name.map(sizes)).all(), "Sınıf sayıları hatalı.")
    comparison = tables["evaluation_baseline_vs_optimized"]
    require(len(comparison) == len(tables["pilot_vs_evaluation"]) == 90
            and comparison.sample_count.eq(len(study.samples)).all(), "Seçim sayıları hatalı.")
    for metric, change in (("psnr_db", "psnr_gain_db"), ("ssim", "ssim_gain")):
        close(comparison["optimized_"+metric]-comparison["baseline_"+metric],
              comparison[change], change)
    close(comparison.baseline_mse-comparison.optimized_mse,
          comparison.mse_reduction_over_baseline, "Eşleştirilmiş MSE")
    require(set(tables["evaluation_metric_disagreement"][UID]).issubset(
        tables["evaluation_negative_improvements"][UID]), "Uyuşmazlık kayıtları hatalı.")


def finish_evaluation(study, quality, benchmark, start):
    """Bütünlüğü denetlenen sonuçlar ve grafikler hazır olunca çalışmayı tamamlar."""
    from .evaluation_plots import create_figures

    metrics = study.output / "metrics"
    ev.verify_snapshots(study)
    print("Reporting | Checking quality, timing and role links", flush=True)
    unique, methods, timing = assemble(study)
    counts = validate_tables(study, unique, methods, timing)
    print("Verified", counts, flush=True)
    for name, frame in zip(RAW_FILES, (unique, methods, timing)):
        save_table(metrics / f"{name}.csv", frame)
    tables = derived_tables(study, unique, methods)
    validate_summaries(study, tables)
    for name, frame in tables.items():
        save_table(metrics / f"{name}.csv", frame)
    print("Reporting | Creating independent evaluation figures", flush=True)
    figures = create_figures(tables, study.output / "figures")
    ev.verify_snapshots(study)
    hashes = {s["image_id"]: ev.digest((study.root / s["relative_path"]).read_bytes())
              for s in study.samples}
    require(all(hashes[s["image_id"]] == s["file_sha256"] for s in study.samples),
            "Görüntü dosyaları değişti.")
    files = [metrics / f"{name}.csv" for name in [*RAW_FILES, *tables]]
    files += [study.output / "figures" / name for name in figures]
    integrity = {"evaluation_id": ev.EVALUATION_ID, "passed": True, "counts": counts,
                 "input_sha256_before": study.manifest["sha256"],
                 "input_sha256_after": ev.input_hashes(study.root),
                 "partitions": study.manifest["inputs"]["partitions"],
                 "snapshots_match": True, "unchanged_evaluation_files": len(hashes),
                 "unique_result_ids_verified": int(unique[UID].nunique()),
                 "role_links_verified": len(methods), "input_digests_verified": len(timing),
                 "timing_groups_verified": len(timing), "seeds_verified": int(unique.seed.nunique()),
                 "file_sha256": {f.relative_to(study.output).as_posix(): ev.digest(f.read_bytes())
                                 for f in files}, "errors": []}
    exp.write_json(metrics / "data_integrity_report.json", integrity)
    losses = tables["evaluation_negative_improvements"]
    disagreement = tables["evaluation_metric_disagreement"]
    detail = classify(methods)
    primary = detail[detail.selection_criterion == "balanced"]
    position_counts = timing.groupby([*KEY, "family_position"]).size()
    summary = {
        "evaluation_id": ev.EVALUATION_ID, "status": "complete", "signature": study.signature,
        "selection_data": "105 pilot images only", "known_noise_type_and_level": True,
        "parameters_unchanged": True, "random_seed": study.config["random_seed"],
        "repetition_index": 0, "ssim": {**study.config["metrics"]["ssim"], **opt.SSIM_CONSTANTS},
        "quality_scan": quality, "benchmark": benchmark, "counts": counts,
        "benchmark_seconds": sum(s["seconds"] for s in benchmark["sessions"]),
        "family_position_range": [int(position_counts.min()), int(position_counts.max())],
        "observations": {
            "unique_any_loss": len(losses), "unique_both_degraded": int(losses.both_degraded.sum()),
            "unique_disagreements": len(disagreement),
            "method_any_loss": int(detail.degraded.sum()),
            "method_disagreements": int(detail.metric_disagreement.sum()),
            "balanced_evaluations": len(primary), "balanced_any_loss": int(primary.degraded.sum()),
            "balanced_both_degraded": int(primary.both_degraded.sum()),
            "balanced_disagreements": int(primary.metric_disagreement.sum()),
            "balanced_both_improved": int(primary.joint_improved.sum())},
        "table_sizes": {name: len(frame) for name, frame in tables.items()},
        "figures": figures, "integrity_passed": True, "errors": [],
        "parent_peak_mib": ev.peak_memory_mb(),
    }
    # Gürültülü giriş önbelleği yalnızca iki oturum arasında gereklidir.
    for sample in study.samples:
        ev.checkpoint_path(study, "inputs", sample).unlink(missing_ok=True)
    summary["runner_seconds"] = perf_counter()-start
    exp.write_json(metrics / "evaluation_summary.json", summary)
    table = tables["evaluation_baseline_vs_optimized"]
    shown = table[table.selection_criterion == "balanced"]
    print(shown[[*GROUP, "optimized_parameter_id", "psnr_gain_db", "ssim_gain",
                 "processing_time_ratio"]].to_string(index=False))
    print("Complete |", counts, flush=True)
    print(f"Total runner time: {summary['runner_seconds']:.3f}s", flush=True)
    return summary
