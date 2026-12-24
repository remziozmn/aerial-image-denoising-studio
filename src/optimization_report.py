"""Parametre sonuçlarını doğrular, filtre içinde sıralar ve seri ölçümle karşılaştırır."""

import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd

from . import experiments as exp
from . import optimization as opt
from .analysis import classify_improvements
from .filters import FILTER_NAMES, prepare_filter
from .optimization import GROUP, KEY, LEVEL, MEASURES


CRITERIA = ("psnr", "ssim", "balanced")
MATCH_TOLERANCE = 1e-10


def save_table(path, table):
    """Yarım bir yazımı tamamlanmış sonuç olarak yayımlamaz."""
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def collect_results(output, progress, pilot, config, grid, references):
    """Her ara kaydı doğruladıktan sonra yalnızca sayısal sonuç ve kimlikleri birleştirir."""
    pieces = []
    candidates, conditions = opt.candidate_list(grid), opt.condition_list(config)
    for sample in pilot.to_dict("records"):
        path = output / "checkpoints" / (sample["image_id"] + ".npz")
        saved = opt.read_checkpoint(path, progress["signature"], sample, conditions,
                                    candidates, references)
        if saved is None:
            raise ValueError(f"Eksik veya geçersiz ara kayıt: {sample['image_id']}")
        pieces.append(pd.DataFrame(saved[0]))
    raw = pd.concat(pieces, ignore_index=True)
    if len(raw) != len(pilot)*len(grid)*len(conditions) or raw.duplicated(KEY).any():
        raise ValueError("Eksik veya mükerrer aday değerlendirmesi.")
    metadata = grid.set_index("parameter_id")
    raw["filter_parameters"] = raw.parameter_id.map(metadata.filter_parameters)
    raw["is_baseline"] = raw.parameter_id.map(metadata.is_baseline)
    return raw


def cross_validate_stage6(raw, baseline):
    """Tohumları metin olarak tutar. Aynı kimlikteki JSON parametrelerini sayısal karşılaştırır."""
    keys = ["image_id", *GROUP]
    past = baseline.rename(columns={"method": "filter_name"})
    current = raw[raw.is_baseline].copy()
    noisy = raw.drop_duplicates(exp.CONDITION).copy()
    noisy["filter_name"] = "noisy"
    noisy["filter_parameters"] = ""
    noisy[["mse", "psnr_db", "ssim"]] = noisy[["noisy_mse", "noisy_psnr_db", "noisy_ssim"]].to_numpy()
    noisy[list(exp.IMPROVEMENTS)] = 0.0
    current = pd.concat([current, noisy], ignore_index=True)
    if current.duplicated(keys).any() or past.duplicated(keys).any():
        raise ValueError("Aşama 6 karşılaştırma anahtarı yineleniyor.")
    current = current.set_index(keys)
    past = past.set_index(keys)
    errors = []
    maxima = dict.fromkeys(MEASURES, 0.0)
    matched, noisy_matched = 0, 0
    for key in current.index.symmetric_difference(past.index):
        errors.append({"key": list(key), "problem": "unmatched"})
    for key in current.index.intersection(past.index):
        old, new = past.loc[key], current.loc[key]
        different = []
        if str(old.seed) != str(new.seed):
            different.append("seed")
        if key[-1] != "noisy" and json.loads(old.filter_parameters) != json.loads(new.filter_parameters):
            different.append("filter_parameters")
        for field in MEASURES:
            difference = abs(float(old[field]) - float(new[field]))
            if not np.isfinite(difference) or difference > MATCH_TOLERANCE:
                different.append(field)
            if np.isfinite(difference):
                maxima[field] = max(maxima[field], difference)
        if different:
            errors.append({"key": list(key), "fields": different})
        elif key[-1] == "noisy":
            noisy_matched += 1
        else:
            matched += 1
    return {"matched_baselines": matched, "matched_noisy": noisy_matched,
            "absolute_tolerance": MATCH_TOLERANCE, "relative_tolerance": 0,
            "keys": keys, "exact_fields": ["seed", "filter_parameters"],
            "max_absolute_differences": maxima, "errors": errors,
            "passed": not errors and matched == 3150 and noisy_matched == 1050}


def parameter_summary(raw, grid, sample_count=105):
    """Her filtre ve düzeyde görüntülere eşit ağırlık verir."""
    if raw.duplicated(KEY).any():
        raise ValueError("Mükerrer deney kaydı.")
    data = classify_improvements(raw.rename(columns={"filter_name": "method"}))
    groups = data.groupby([*LEVEL, "parameter_id"], sort=True)
    stats = groups.agg(
        sample_count=("image_id", "nunique"), mean_mse=("mse", "mean"),
        mean_psnr_db=("psnr_db", "mean"), median_psnr_db=("psnr_db", "median"),
        mean_ssim=("ssim", "mean"), median_ssim=("ssim", "median"),
        mean_delta_psnr_db=("delta_psnr_db", "mean"), mean_delta_ssim=("delta_ssim", "mean"),
        mean_mse_reduction_percent=("mse_reduction_percent", "mean"),
        psnr_improvement_rate=("psnr_improved", "mean"),
        ssim_improvement_rate=("ssim_improved", "mean"),
        joint_improvement_rate=("joint_improved", "mean"),
        metric_disagreement_rate=("metric_disagreement", "mean"),
        noisy_psnr_db=("noisy_psnr_db", "mean"), noisy_ssim=("noisy_ssim", "mean"),
        noisy_mse=("noisy_mse", "mean"),
    )
    stats[["std_psnr_db", "std_ssim"]] = groups[["psnr_db", "ssim"]].std(ddof=1)
    if not stats.sample_count.eq(sample_count).all() or len(stats) != len(grid)*10:
        raise ValueError("Aday özetinde eksik koşul veya örnek var.")
    merged = stats.reset_index().merge(grid, on="parameter_id", validate="many_to_one")
    if len(merged) != len(stats):
        raise ValueError("Parametre kimliği ızgarada yok.")
    merged["boundary_fields"] = merged.parameter_id.map(parameter_boundaries(grid))
    return rank_candidates(merged)


def parameter_boundaries(grid):
    """Her arama ekseninin alt ve üst sınırına denk gelen adayları işaretler."""
    boundaries = {}
    for _, family in grid.groupby("filter_name"):
        fields = list(json.loads(family.filter_parameters.iloc[0]))
        # Gaussian için iki eş standart sapma tek arama eksenidir.
        fields = [f for f in fields if f != "sigma_y"]
        limits = {f: (family[f].min(), family[f].max()) for f in fields}
        for row in family.itertuples():
            flags = []
            for field in fields:
                value = getattr(row, field)
                lo, hi = limits[field]
                if value in (lo, hi):
                    label = "sigma" if field == "sigma_x" else field
                    flags.append(f"{label}={'min' if value == lo else 'max'}")
            boundaries[row.parameter_id] = "|".join(flags)
    return boundaries


def rank_candidates(summary):
    """Ortalama sıraları yalnızca aynı filtre ve gürültü koşulu içinde hesaplar."""
    ranked = summary.copy()
    groups = ranked.groupby(GROUP)
    ranked["rank_psnr"] = groups.mean_psnr_db.rank(method="average", ascending=False)
    ranked["rank_ssim"] = groups.mean_ssim.rank(method="average", ascending=False)
    ranked["balanced_rank"] = (ranked.rank_psnr + ranked.rank_ssim) / 2
    return ranked


def select_parameters(ranked):
    """Eşitlikleri ikincil kalite, komşuluk boyutu ve ardından kimlik sırası ile çözer."""
    priorities = {
        "psnr": ["mean_psnr_db", "mean_ssim"],
        "ssim": ["mean_ssim", "mean_psnr_db"],
        "balanced": ["balanced_rank", "mean_ssim", "mean_psnr_db"],
    }
    selections = []
    for criterion, fields in priorities.items():
        order = [*fields, "neighborhood_size", "parameter_id"]
        ascending = [field not in ("mean_psnr_db", "mean_ssim") for field in order]
        chosen = ranked.sort_values(order, ascending=ascending).drop_duplicates(GROUP).copy()
        chosen["criterion"] = criterion
        selections.append(chosen.sort_values(GROUP))
    return pd.concat(selections, ignore_index=True)


def compare_choices(summary, selected):
    """Seçilen adayları aynı ailedeki sabit parametrelere ve gürültülü girdiye bağlar."""
    fields = ["parameter_id", "filter_parameters", "mean_psnr_db", "mean_ssim", "mean_mse"]
    baseline = summary[summary.is_baseline][GROUP + fields]
    left = selected[GROUP + ["criterion", *fields, "noisy_psnr_db", "noisy_ssim", "noisy_mse",
                             "mean_delta_psnr_db", "mean_delta_ssim", "mean_mse_reduction_percent"]]
    labels = ["parameter_id", "parameters", "psnr_db", "ssim", "mse"]
    result = left.rename(columns=dict(zip(fields, ["optimized_" + s for s in labels]))).merge(
        baseline.rename(columns=dict(zip(fields, ["baseline_" + s for s in labels]))),
        on=GROUP, validate="many_to_one")
    result["psnr_gain_db"] = result.optimized_psnr_db - result.baseline_psnr_db
    result["ssim_gain"] = result.optimized_ssim - result.baseline_ssim
    result["mse_reduction_over_baseline"] = result.baseline_mse - result.optimized_mse
    return result


def parameter_export(selected, search):
    """Pilot seçimlerini açık bir gürültü türü ve sayısal düzey ile saklar."""
    conditions = []
    for (kind, level), rows in selected.groupby(LEVEL):
        choices = {name: {} for name in FILTER_NAMES}
        for row in rows.itertuples():
            choices[row.filter_name][row.criterion] = {
                "parameter_id": row.parameter_id, "parameters": json.loads(row.filter_parameters)}
        if any(set(item) != set(CRITERIA) for item in choices.values()):
            raise ValueError("Eksik seçim.")
        conditions.append({"noise_type": kind, "noise_level": float(level), "filters": choices})
    return {"optimization_id": search["optimization_id"], "baseline_id": exp.BASELINE_ID,
            "selection_data": "105 pilot images only", "independent_evaluation_performed": False,
            "noise_type_and_level_known": True, "conditions": conditions}


def benchmark_plan(summary, selected):
    """Aynı koşuldaki aynı kimliği tek ölçüm grubunda birleştirir."""
    fields = [*GROUP, "parameter_id", "filter_parameters", "mean_psnr_db", "mean_ssim"]
    fixed = summary[summary.is_baseline][fields].assign(criterion="baseline")
    rows = pd.concat([fixed, selected[fields + ["criterion"]]], ignore_index=True)
    plan = rows.groupby(fields, sort=False, as_index=False).agg(roles=("criterion", "|".join))
    plan["benchmark_id"] = [f"{r.noise_type}_{r.noise_level:g}_{r.parameter_id}"
                            for r in plan.itertuples()]
    if plan.duplicated([*LEVEL, "parameter_id"]).any() or not plan.benchmark_id.is_unique:
        raise ValueError("Tekrarlı süre ölçümü planlandı.")
    return plan


def measurement_order(by_filter, image_index, condition_index):
    """Aileler ve aile içindeki adaylar ayrı döner. Her aile 35 kez ilk sıradadır."""
    offset = (image_index + condition_index) % len(FILTER_NAMES)
    families = FILTER_NAMES[offset:] + FILTER_NAMES[:offset]
    for family_position, name in enumerate(families, 1):
        options = by_filter[name]
        start = (image_index // len(families) + image_index % len(families)
                 + condition_index) % len(options)
        for position, candidate in enumerate(options[start:] + options[:start], 1):
            yield family_position, position, candidate


def benchmark_selected(pilot, plan, config, inputs_for_image):
    """Tek süreçte her gerçek adayın çıktısını beş kez ölçer. Ayarlar çağıran tarafından korunur."""
    benchmark = config["benchmark"]
    conditions = opt.condition_list(config)
    parameters = {r.parameter_id: (r.filter_name, json.loads(r.filter_parameters))
                  for r in plan.itertuples()}
    layouts = {key: {name: list(group[group.filter_name == name].sort_values("parameter_id").itertuples())
                     for name in FILTER_NAMES} for key, group in plan.groupby(LEVEL)}
    records, warmups = [], {}
    for index, sample in enumerate(pilot.itertuples()):
        inputs, seeds = inputs_for_image(sample)
        inputs.flags.writeable = False
        if index == 0:
            for pid, (name, params) in parameters.items():
                call = prepare_filter(inputs[0], name, params)
                warmups[pid] = exp._warm_up(call, benchmark["warmup_runs"])
        for j, key in enumerate(conditions):
            array = inputs[j]
            order = measurement_order(layouts[key], index, j)
            for order_pos, (family_pos, inner_pos, item) in enumerate(order, 1):
                name, params = parameters[item.parameter_id]
                call = prepare_filter(array, name, params)
                _, stats = exp._measure_filter(call, array.shape, benchmark["timing_repetitions"])
                records.append({
                    "image_id": sample.image_id, "filename": sample.filename,
                    "class_name": sample.class_name, "width": sample.width, "height": sample.height,
                    "noise_type": key[0], "noise_level": key[1], "seed": str(seeds[j]),
                    "repetition_index": 0, "filter_name": name, "parameter_id": item.parameter_id,
                    "filter_parameters": item.filter_parameters, "benchmark_id": item.benchmark_id,
                    "roles": item.roles, "order_position": order_pos, "family_position": family_pos,
                    "within_filter_position": inner_pos, **stats,
                })
        if (index + 1) % 15 == 0:
            print(f"Serial benchmark {index+1}/{len(pilot)} | Groups {len(records)}", flush=True)
    timings = pd.DataFrame(records)
    validate_timings(timings, plan, len(pilot), benchmark["timing_repetitions"])
    return timings, warmups


def validate_timings(timings, plan, count, repetitions):
    keys = ["benchmark_id", "image_id"]
    if (timings.duplicated(keys).any() or set(timings.benchmark_id) != set(plan.benchmark_id)
            or not timings.groupby("benchmark_id").size().eq(count).all()):
        raise ValueError("Eksik veya mükerrer süre ölçümü.")
    raw = timings[[f"time_run_{i+1}_ms" for i in range(repetitions)]].to_numpy()
    if (not np.isfinite(raw).all() or (raw < 0).any()
            or not np.allclose(np.median(raw, axis=1), timings.time_median_ms, rtol=0, atol=1e-12)
            or not np.allclose(np.std(raw, axis=1), timings.time_std_ms, rtol=0, atol=1e-12)):
        raise ValueError("Ham sürelerle özetler eşleşmiyor.")
    if count % 3 == 0:
        positions = timings.groupby(["benchmark_id", "family_position"]).size()
        if len(positions) != len(plan)*3 or not positions.eq(count // 3).all():
            raise ValueError("Filtre ailelerinin çalışma sırası dengeli değil.")


def timing_statistics(timings, plan):
    summary = timings.groupby("benchmark_id").agg(
        sample_count=("image_id", "nunique"), median_time_ms=("time_median_ms", "median"),
        mean_time_ms=("time_median_ms", "mean"), std_time_ms=("time_median_ms", "std"),
        median_ms_per_megapixel=("time_ms_per_megapixel", "median"))
    return plan.join(summary, on="benchmark_id", validate="one_to_one")


def link_timings(comparison, timings):
    """Bir kimliğin bütün seçim ölçütlerine aynı zaman gözlemini bağlar."""
    table = comparison.copy()
    for role in ("baseline", "optimized"):
        subset = timings[LEVEL + ["parameter_id", "benchmark_id", "median_time_ms"]].copy()
        subset = subset.rename(columns={k: f"{role}_{k}" for k in subset if k not in LEVEL})
        table = table.merge(subset, on=[*LEVEL, f"{role}_parameter_id"], validate="many_to_one")
    if len(table) != len(comparison):
        raise ValueError("Bir seçimin zaman kaydı bulunamadı.")
    table["time_change_ms"] = table.optimized_median_time_ms - table.baseline_median_time_ms
    table["time_change_percent"] = 100 * table.time_change_ms / table.baseline_median_time_ms
    return table


def finish_optimization(root, output, config, search, pilot, grid, references, baseline, progress, start):
    """Havuz kapandıktan sonra kayıtları, parametre seçimlerini ve süreleri doğrular."""
    from run_metrics_validation import save_environment
    from .optimization_plots import create_optimization_figures

    metrics = output / "metrics"
    raw = collect_results(output, progress, pilot, config, grid, references)
    save_table(metrics / "optimization_raw_results.csv", raw)
    cross = cross_validate_stage6(raw, baseline)
    exp.write_json(metrics / "cross_validation_stage6.json", cross)
    if not cross["passed"]:
        raise ValueError("Aşama 6 ile fark var. cross_validation_stage6.json dosyasını inceleyin.")
    print(f"Stage 6 matches: {cross['matched_baselines']} filtered, {cross['matched_noisy']} noisy",
          flush=True)
    summary = parameter_summary(raw, grid)
    selected = select_parameters(summary)
    if len(summary) != 1400 or len(selected) != 90 or selected.duplicated(GROUP+["criterion"]).any():
        raise ValueError("Özet veya seçim sayısı geçersiz.")
    comparison = compare_choices(summary, selected)
    plan = benchmark_plan(summary, selected)
    save_table(metrics / "optimization_parameter_summary.csv", summary)
    for criterion in CRITERIA:
        save_table(metrics / f"best_{criterion}_parameters.csv",
                   selected[selected.criterion == criterion])
    export = parameter_export(selected, search)
    exp.write_json(root / "config/optimized_parameters_v1.json", export)

    conditions = opt.condition_list(config)

    def read_inputs(sample):
        path = output / "checkpoints" / f"{sample.image_id}.npz"
        with np.load(path, allow_pickle=False) as saved:
            arrays = saved["inputs"]
        seeds = []
        for array, (kind, level) in zip(arrays, conditions, strict=True):
            seed, digest = references[sample.image_id, kind, level]
            if hashlib.sha256(array).hexdigest() != digest:
                raise ValueError("Zaman ölçümü girdisi değişmiş.")
            seeds.append(seed)
        return arrays, seeds

    print(f"Serial benchmark | {len(plan)} distinct condition / parameter pairs", flush=True)
    with exp.benchmark_settings(config["benchmark"]):
        save_environment(metrics, config["benchmark"])
        env_path = metrics / "benchmark_environment.json"
        environment = json.loads(env_path.read_text(encoding="utf-8"))
        environment.update(search_workers=search["workers"], opencv_threads_per_worker=1,
                           benchmark_workers=1, search_pool_closed=True)
        exp.write_json(env_path, environment)
        timing_start = perf_counter()
        timings, warmups = benchmark_selected(pilot, plan, config, read_inputs)
        benchmark_seconds = perf_counter() - timing_start
    time_summary = timing_statistics(timings, plan)
    comparison = link_timings(comparison, time_summary)
    save_table(metrics / "optimized_timing.csv", timings)
    save_table(metrics / "optimized_timing_summary.csv", time_summary)
    save_table(metrics / "baseline_vs_optimized.csv", comparison)
    figures = create_optimization_figures(summary, comparison, time_summary, output / "figures")
    counts = {
        "images": len(pilot), "classes": int(pilot.class_name.nunique()),
        "conditions": len(references), "parameters": len(grid), "filtered_evaluations": len(raw),
        "by_filter": raw.filter_name.value_counts().to_dict(), "parameter_summaries": len(summary),
        "selections": len(selected), "roles_with_baseline": len(comparison)+30,
        "distinct_benchmark_pairs": len(plan), "distinct_benchmark_parameters": len(warmups),
        "warmup_calls": sum(warmups.values()), "timing_groups": len(timings),
        "timing_measurements": int(timings.filter(regex="^time_run_").size),
    }
    result = {
        "status": "complete", "optimization_id": search["optimization_id"],
        "pilot_only": True, "evaluation_performed": False, "known_noise_conditions": True,
        "base_seed": config["random_seed"], "repetition_index": 0,
        "ssim": {**config["metrics"]["ssim"], **opt.SSIM_CONSTANTS},
        "search": progress, "counts": counts, "warmups_by_parameter": warmups,
        "cross_validation_stage6": cross, "benchmark_seconds": benchmark_seconds,
        "boundary_selections": int(selected.boundary_fields.ne("").sum()),
        "figures": figures, "errors": [], "runner_seconds": perf_counter() - start,
    }
    exp.write_json(metrics / "optimization_summary.json", result)
    fields = [*GROUP, "optimized_parameter_id", "psnr_gain_db", "ssim_gain", "time_change_ms"]
    print(comparison[comparison.criterion == "balanced"][fields].to_string(index=False))
    print(json.dumps(counts, indent=2))
    print(f"Total runner time: {result['runner_seconds']:.3f}s", flush=True)
    return result
