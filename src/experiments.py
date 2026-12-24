"""Pilot görüntüler üzerinde gürültü, filtre, kalite ve süre doğrulamalarını yürütür."""

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import pandas as pd

from .dataset import SAMPLE_COLUMNS, read_image, select_samples
from .filters import FILTER_NAMES, apply_all_filters, prepare_filter
from .metrics import SSIM_CONSTANTS, calculate_quality_improvement, calculate_quality_metrics
from .noise import generate_noisy_image, noise_seed


# Bu örnekler pilot listesinden seçildi. Gösterim sırası sınıf karşılaştırmasında korunur.
EXAMPLES = {
    "airplane": "airplane19.tif", "forest": "forest20.tif", "beach": "beach03.tif",
    "harbor": "harbor44.tif", "chaparral": "chaparral69.tif",
}
ERROR_LIMIT = 6


def noise_levels(config):
    """Deney koşullarını tek yapılandırma dosyasından okur."""
    params = config["noise"]
    gaussian = params["gaussian"]
    impulses = params["salt_pepper"]
    if not np.isfinite(gaussian["mean"]) or not 0 <= impulses["salt_ratio"] <= 1:
        raise ValueError("Gürültü ortalamasını ve salt_ratio değerini kontrol edin.")
    levels = {"gaussian": gaussian["sigma_levels"], "salt_pepper": impulses["density_levels"]}
    for name, values in levels.items():
        if len(values) != 5 or len(set(values)) != len(values):
            raise ValueError(f"{name} için beş farklı seviye gerekiyor.")
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"{name} deney seviyeleri pozitif ve sonlu olmalıdır.")
    if max(levels["salt_pepper"]) > 1:
        raise ValueError("Gürültü yoğunluğu birden büyük olamaz.")
    return {name: sorted(values) for name, values in levels.items()}


def select_examples(pilot):
    selected = {}
    for name, filename in EXAMPLES.items():
        rows = pilot[pilot.class_name == name].sort_values("relative_path")
        if rows.empty:
            raise ValueError(f"Pilot görüntü bulunamadı: {name}")
        matching = rows[rows.filename == filename]
        row = (matching if not matching.empty else rows).iloc[0]
        selected[name] = {"image_id": row.image_id, "filename": row.filename}
    return selected


def gaussian_passes(stats):
    """Normal örneklem ortalaması ile standart sapmasını altı standart hatayla sınar."""
    n = stats["channel_count"]
    sigma = stats["target_sigma"]
    return bool(
        abs(stats["raw_mean"] - stats["target_mean"]) <= ERROR_LIMIT * sigma / np.sqrt(n)
        and abs(stats["raw_std"] - sigma) <= ERROR_LIMIT * sigma / np.sqrt(2 * (n - 1))
    )


def salt_pepper_passes(stats):
    count = stats["selected_pixels"]
    return (
        count == round(stats["total_pixels"] * stats["target_density"])
        and stats["unique_positions"] == count
        and stats["salt_pixels"] == round(count * stats["salt_ratio"])
        and stats["salt_pixels"] + stats["pepper_pixels"] == count
        and stats["changed_pixels"] + stats["selected_unchanged"] == count
    )


def run_pilot(root, pilot, config, examples, repetition_index=0):
    """Sadece ölçümleri, histogram sayaçlarını ve gerekli görselleri bellekte tutar."""
    levels = noise_levels(config)
    rows = {kind: [] for kind in levels}
    mean = config["noise"]["gaussian"]["mean"]
    histograms = {}
    for sigma in levels["gaussian"]:
        edges = np.linspace(mean - 8 * sigma, mean + 8 * sigma, 161)
        histograms[sigma] = (edges, np.zeros(len(edges) - 1, dtype=np.int64))

    figures = {}
    for index, row in enumerate(pilot.itertuples(), 1):
        image = read_image(root / row.relative_path)
        height, width = image.shape[:2]
        show = examples.get(row.class_name, {}).get("image_id") == row.image_id
        if show:
            figures[row.class_name] = {"original": image}
        for kind, values in levels.items():
            for level in values:
                noisy, stats, raw = generate_noisy_image(
                    image, row.image_id, kind, level, config, repetition_index, return_details=True
                )
                if kind == "gaussian":
                    edges, counts = histograms[level]
                    counts += np.histogram(raw, bins=edges)[0]
                    passed = gaussian_passes(stats)
                else:
                    passed = salt_pepper_passes(stats)
                rows[kind].append({
                    "image_id": row.image_id, "class_name": row.class_name,
                    "filename": row.filename, "width": width, "height": height,
                    "noise_type": kind, "noise_level": level, "repetition_index": repetition_index,
                    **stats, "validation_passed": passed,
                })
                if show and (row.class_name == "airplane" or level == values[len(values) // 2]):
                    figures[row.class_name][kind, level] = noisy
        if index == 1 or index % 10 == 0 or index == len(pilot):
            print(f"Processing pilot image {index}/{len(pilot)}", flush=True)
    tables = {name: pd.DataFrame(records) for name, records in rows.items()}
    return tables, histograms, figures


def pooled_moments(group, source):
    """Görüntülerin örnek sayılarını ve grup içi varyanslarını birlikte kullanır."""
    weights = group.channel_count
    means = group[f"{source}_mean"]
    mean = np.average(means, weights=weights)
    variance = np.average(group[f"{source}_std"] ** 2 + (means - mean) ** 2, weights=weights)
    return {f"{source}_mean": float(mean), f"{source}_std": float(np.sqrt(variance))}


def summarize_noise(tables, histograms):
    """Her seviyeyi kendi toplam kanal veya piksel sayısına göre özetler."""
    gaussian = []
    for sigma, group in tables["gaussian"].groupby("noise_level"):
        n = int(group.channel_count.sum())
        lower = int(group.lower_clipped_count.sum())
        upper = int(group.upper_clipped_count.sum())
        item = {
            "target_sigma": float(sigma), "target_mean": float(group.target_mean.iloc[0]),
            "applications": len(group), "channel_count": n,
            **pooled_moments(group, "raw"), **pooled_moments(group, "difference"),
            "lower_clip_ratio": lower / n, "upper_clip_ratio": upper / n,
            "clip_ratio": (lower + upper) / n,
            "histogram_count": int(histograms[sigma][1].sum()),
            "failed_images": int((~group.validation_passed).sum()),
        }
        item["passed"] = gaussian_passes(item) and item["failed_images"] == 0
        gaussian.append(item)

    salt_pepper = []
    for density, group in tables["salt_pepper"].groupby("noise_level"):
        total = int(group.total_pixels.sum())
        selected = int(group.selected_pixels.sum())
        changed = int(group.changed_pixels.sum())
        salt_pepper.append({
            "target_density": float(density), "applications": len(group),
            "total_pixels": total, "selected_pixels": selected,
            "salt_pixels": int(group.salt_pixels.sum()), "pepper_pixels": int(group.pepper_pixels.sum()),
            "changed_pixels": changed, "selected_unchanged": selected - changed,
            "selection_ratio": selected / total, "changed_ratio": changed / total,
            "failed_images": int((~group.validation_passed).sum()),
            "passed": bool(group.validation_passed.all()),
        })
    seeds = [int(seed) for table in tables.values() for seed in table.seed]
    return {
        "total_applications": len(seeds), "unique_seeds": len(set(seeds)),
        "applications_by_type": {name: len(table) for name, table in tables.items()},
        "gaussian": gaussian, "salt_pepper": salt_pepper,
        "standard_error_limit": ERROR_LIMIT,
        "validation_passed": len(set(seeds)) == len(seeds) and all(
            item["passed"] for item in gaussian + salt_pepper
        ),
    }


def save_noise_results(metrics: Path, tables: dict, summary: dict):
    metrics.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(metrics / f"{name}_noise_validation.csv", index=False)
    (metrics / "noise_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_filter_pilot(root: Path, config: dict):
    """Değerlendirme görüntülerini açmadan kayıtları ve Aşama 3 koşullarını doğrular."""
    samples = root / "data/samples"
    metrics = root / config["results_path"] / "metrics"
    pilot, evaluation, excluded = [
        pd.read_csv(samples / f"{name}_samples.csv") for name in ("pilot", "evaluation", "excluded")
    ]
    inventory = pd.read_csv(metrics / "dataset_inventory.csv")
    saved = inventory.loc[inventory.is_pilot, SAMPLE_COLUMNS]
    if ([len(pilot), len(evaluation), len(excluded)] != [105, 1994, 1]
            or not pilot.class_name.value_counts().eq(5).all()
            or not pilot.sort_values("image_id", ignore_index=True).equals(
                saved.sort_values("image_id", ignore_index=True))):
        raise ValueError("Pilot listesi veya deney kümesi sayıları envanterle uyuşmuyor.")
    if not pd.concat([pilot, evaluation, excluded]).image_id.is_unique:
        raise ValueError("Deney listelerinde çakışan kimlikler var.")

    previous = json.loads((metrics / "noise_summary.json").read_text(encoding="utf-8"))
    levels = noise_levels(config)
    if (previous["levels"] != levels or previous["base_seed"] != config["random_seed"]
            or previous["repetition_index"] != 0 or not previous["validation_passed"]):
        raise ValueError("Gürültü ayarları Aşama 3 sonuçlarıyla uyuşmuyor.")
    references = {}
    for kind, values in levels.items():
        table = pd.read_csv(metrics / f"{kind}_noise_validation.csv", dtype={"seed": str})
        if len(table) != len(pilot) * len(values) or not table.validation_passed.all():
            raise ValueError(f"Aşama 3 kayıtları eksik veya geçersiz: {kind}")
        for item in table.itertuples():
            key = (item.image_id, item.noise_type, item.noise_level)
            if key in references or item.repetition_index != 0 or item.noise_type != kind:
                raise ValueError(f"Geçersiz gürültü kaydı: {key}")
            references[key] = (int(item.seed), item.output_sha256)
    return pilot, previous["figures"], references


def validate_filter_output(result, original, noisy, original_copy, noisy_copy):
    """Kanal sırasını dönüştürmeden tüm RGB değerleri üzerinden çıktı özetini çıkarır."""
    valid = isinstance(result, np.ndarray) and result.size > 0
    low, high = (int(result.min()), int(result.max())) if valid else (None, None)
    checks = {
        "shape_preserved": valid and result.shape == original.shape == noisy.shape,
        "dtype_preserved": valid and result.dtype == original.dtype == noisy.dtype == np.uint8,
        "channels_preserved": valid and result.ndim == 3 and result.shape[2] == 3,
        "range_valid": valid and 0 <= low <= high <= 255,
        "original_unchanged": np.array_equal(original, original_copy),
        "noisy_input_unchanged": np.array_equal(noisy, noisy_copy),
        "independent_output": valid and not np.shares_memory(result, noisy)
                              and not np.shares_memory(result, original),
    }
    return {
        "output_min": low, "output_max": high,
        "output_mean": float(result.mean()) if valid else None,
        "output_std": float(result.std()) if valid else None,
        **checks, "validation_passed": all(checks.values()),
    }


def replay_noise(original, key, config, references):
    """Gürültüyü bir kez üretir ve Aşama 3 kaydıyla karşılaştırır."""
    seed = noise_seed(config["random_seed"], *key, repetition_index=0)
    noisy = generate_noisy_image(original, *key, config, repetition_index=0)
    digest = hashlib.sha256(noisy.tobytes()).hexdigest()
    if references.get(key) != (seed, digest):
        raise ValueError(f"Aşama 3 ile eşleşmeyen gürültülü girdi: {key}")
    return noisy, seed, digest


def run_filter_pilot(root, pilot, config, references, needed):
    """Her koşulda bir kez üretilen girişin Aşama 3 ile eşleşmesini denetler."""
    levels = noise_levels(config)
    params = config["filters"]
    rows, images = [], {}
    for index, row in enumerate(pilot.itertuples(), 1):
        original = read_image(root / row.relative_path)
        original_copy = original.copy()
        original.flags.writeable = False
        height, width = original.shape[:2]
        for kind, values in levels.items():
            for level in values:
                key = (row.image_id, kind, level)
                noisy, seed, digest = replay_noise(original, key, config, references)
                noisy_copy = noisy.copy()
                outputs = apply_all_filters(noisy, params)
                for name, result in outputs.items():
                    checks = validate_filter_output(result, original, noisy, original_copy, noisy_copy)
                    rows.append({
                        "image_id": row.image_id, "class_name": row.class_name,
                        "filename": row.filename, "width": width, "height": height,
                        "noise_type": kind, "noise_level": level, "seed": seed,
                        "repetition_index": 0, "filter_name": name,
                        "filter_parameters": json.dumps(params[name], sort_keys=True),
                        "noisy_sha256": digest, **checks,
                    })
                if key in needed:
                    images[key] = (original, noisy, *(outputs[name] for name in FILTER_NAMES))
        if index == 1 or index % 10 == 0 or index == len(pilot):
            print(f"Pilot images: {index}/{len(pilot)} | Filter outputs: {len(rows)}", flush=True)
    return pd.DataFrame(rows), images


def save_filter_results(metrics, table, config, plan):
    """Önceki deney dosyalarına dokunmadan filtre sonuçlarını kaydeder."""
    failed = table[~table.validation_passed]
    keys = ["image_id", "noise_type", "noise_level", "repetition_index"]
    conditions = table.groupby(keys)
    if (not conditions.size().eq(len(FILTER_NAMES)).all()
            or not conditions.filter_name.nunique().eq(len(FILTER_NAMES)).all()
            or not conditions.noisy_sha256.nunique().eq(1).all()):
        raise ValueError("Her gürültülü girdi için üç bağımsız filtre kaydı bekleniyor.")
    summary = {
        "opencv_version": cv2.__version__,
        "filter_parameters": config["filters"],
        "base_seed": config["random_seed"], "repetition_index": 0,
        "pilot_images": int(table.image_id.nunique()),
        "noise_generations": conditions.ngroups,
        "matched_stage3_inputs": conditions.ngroups,
        "filter_applications": len(table),
        "by_filter": table.filter_name.value_counts().to_dict(),
        "by_noise_type": table.noise_type.value_counts().to_dict(),
        "successful_validations": int(table.validation_passed.sum()),
        "failed_validations": len(failed),
        "original_unchanged": bool(table.original_unchanged.all()),
        "noisy_input_unchanged": bool(table.noisy_input_unchanged.all()),
        "figures": plan,
        "errors": failed.to_dict("records"),
    }
    metrics.mkdir(parents=True, exist_ok=True)
    table.to_csv(metrics / "filter_validation.csv", index=False)
    (metrics / "filter_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


@contextmanager
def benchmark_settings(benchmark_config):
    """OpenCV'nin genel ayarlarını hata oluşsa da başlangıç değerlerine döndürür."""
    for key in ("warmup_runs", "timing_repetitions", "opencv_threads"):
        value = benchmark_config[key]
        if type(value) is not int or value < (0 if key == "warmup_runs" else 1):
            raise ValueError(f"Geçersiz ölçüm ayarı: {key}")
    threads = benchmark_config["opencv_threads"]
    opencl = benchmark_config["use_opencl"]
    if not isinstance(opencl, bool):
        raise ValueError("use_opencl bir mantıksal değer olmalıdır.")
    previous_threads = cv2.getNumThreads()
    previous_opencl = cv2.ocl.useOpenCL()
    try:
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(opencl)
        if cv2.getNumThreads() != threads or cv2.ocl.useOpenCL() != opencl:
            raise RuntimeError("OpenCV ölçüm ayarlarını uygulayamadı.")
        yield
    finally:
        try:
            cv2.setNumThreads(previous_threads)
        finally:
            cv2.ocl.setUseOpenCL(previous_opencl)


def _warm_up(call, runs):
    for _ in range(runs):
        call()
    return runs


def _measure_filter(call, shape, repetitions):
    """Sadece önceden hazırlanmış OpenCV çağrısını iki sayaç okuması arasına alır."""
    # Kalite hesapları ve dosya okuma süresi bu ölçüme dahil edilmez.
    durations = []
    outputs = []
    for _ in range(repetitions):
        start = time.perf_counter_ns()
        result = call()
        end = time.perf_counter_ns()
        if end < start:
            raise RuntimeError("Zamanlayıcı geriye gitti.")
        durations.append((end - start) / 1_000_000)
        outputs.append(result)

    first = outputs[0]
    if any(other.dtype != first.dtype or not np.array_equal(first, other)
           for other in outputs[1:]):
        raise RuntimeError("Ölçüm tekrarları aynı filtre çıktısını üretmedi.")
    median = float(np.median(durations))
    megapixels = shape[0] * shape[1] / 1_000_000
    return first, {
        **{f"time_run_{i}_ms": t for i, t in enumerate(durations, 1)},
        "time_mean_ms": float(np.mean(durations)),
        "time_median_ms": median,
        "time_std_ms": float(np.std(durations, ddof=0)),
        "time_min_ms": min(durations), "time_max_ms": max(durations),
        "time_ms_per_megapixel": median / megapixels,
    }


def benchmark_filter(image, filter_name, parameters, benchmark_config):
    """Tek bir filtreyi bağımsız olarak ısıtır, ölçer ve ilk çıktıyı sürelerle döndürür."""
    with benchmark_settings(benchmark_config):
        call = prepare_filter(image, filter_name, parameters)
        _warm_up(call, benchmark_config["warmup_runs"])
        return _measure_filter(call, image.shape, benchmark_config["timing_repetitions"])


VALIDATION_LEVELS = {"gaussian": 20, "salt_pepper": 0.05}
IMPROVEMENTS = ("delta_psnr_db", "delta_ssim", "mse_reduction", "mse_reduction_percent")


def load_validation_samples(root, config):
    """Aşama 4 sınıf karşılaştırmalarını pilot listesi ve iki deney kaydıyla eşleştirir."""
    pilot, _, references = load_filter_pilot(root, config)
    metrics = root / config["results_path"] / "metrics"
    previous = json.loads((metrics / "filter_summary.json").read_text(encoding="utf-8"))
    if (config["filters"] != previous["filter_parameters"] or previous["failed_validations"]
            or config["random_seed"] != 42 or previous["base_seed"] != 42
            or previous["repetition_index"] != 0):
        raise ValueError("Aşama 4 filtre ayarlarını, tohumunu ve sonuçlarını kontrol edin.")

    selected = []
    for number, (kind, level) in enumerate(VALIDATION_LEVELS.items(), 3):
        rows = previous["figures"][f"{number:02}_{kind}_class_comparison.png"]["rows"]
        ids = [row["image_id"] for row in rows]
        if (len(ids) != len(EXAMPLES) or len(set(ids)) != len(ids)
                or (selected and set(ids) != set(selected))):
            raise ValueError("İki karşılaştırmada aynı beş görüntü bulunmalıdır.")
        for row in rows:
            if (row["noise_type"] != kind or row["noise_level"] != level
                    or EXAMPLES.get(row["class_name"]) != row["filename"]
                    or not ((pilot.image_id == row["image_id"]) & (pilot.filename == row["filename"])
                            & (pilot.class_name == row["class_name"])).any()):
                raise ValueError("Aşama 4 örnekleri pilot listesi veya koşullarla uyuşmuyor.")
        if not selected:
            selected = ids

    # CSV tohumlarını kayan noktaya dönüştürmek duyarlık kaybına yol açabilir.
    table = pd.read_csv(metrics / "filter_validation.csv", dtype={"seed": str})
    keys = {(image_id, kind, level) for image_id in selected
            for kind, level in VALIDATION_LEVELS.items()}
    matching = table[table.image_id.isin(selected)]
    seen = set()
    for row in matching.itertuples():
        key = (row.image_id, row.noise_type, row.noise_level)
        if key not in keys:
            continue
        if (row.repetition_index != 0 or not row.validation_passed
                or references.get(key) != (int(row.seed), row.noisy_sha256)
                or json.loads(row.filter_parameters) != config["filters"][row.filter_name]
                or (key, row.filter_name) in seen):
            raise ValueError(f"Aşama 4 kaydı uyuşmuyor: {key}")
        seen.add((key, row.filter_name))
    if seen != {(key, name) for key in keys for name in FILTER_NAMES}:
        raise ValueError("Aşama 4 kayıtları eksik.")
    samples = pilot.set_index("image_id").loc[selected].reset_index()
    return samples, {key: references[key] for key in keys}


def _score(reference, candidate, settings, checks):
    """Sıfır olmayan hata için PSNR sonucunu ayrıca OpenCV ile denetler."""
    scores = calculate_quality_metrics(reference, candidate, settings)
    if scores["mse"] > 0:
        difference = abs(scores["psnr_db"] - cv2.PSNR(reference, candidate, settings["data_range"]))
        if not difference <= 1e-8:
            raise ValueError("PSNR sonucu OpenCV ile uyuşmuyor.")
        checks["psnr_opencv_matches"] += 1
        checks["max_psnr_difference_db"] = max(checks["max_psnr_difference_db"], difference)
    elif not np.isposinf(scores["psnr_db"]):
        raise ValueError("Sıfır MSE için pozitif sonsuz PSNR bekleniyor.")
    if not np.isfinite(scores["ssim"]) or not 0 <= scores["mse"] <= settings["data_range"] ** 2:
        raise ValueError("Geçersiz MSE veya SSIM değeri.")
    return scores


def run_quality_validation(root, config, samples, references):
    """Yalnızca beş örneği işler. Çağıran, ölçüm ayarlarını benchmark_settings ile açar."""
    if len(samples) != len(EXAMPLES) or set(samples.filename) != set(EXAMPLES.values()):
        raise ValueError("Kalite doğrulaması için belirtilen beş pilot görüntü gerekiyor.")
    settings = config["metrics"]
    benchmark = config["benchmark"]
    filters = config["filters"]
    originals = {row.image_id: read_image(root / row.relative_path) for row in samples.itertuples()}
    snapshots = {key: value.copy() for key, value in originals.items()}
    checks = {"psnr_opencv_matches": 0, "max_psnr_difference_db": 0.0}
    conditions = []
    for row in samples.itertuples():
        original = originals[row.image_id]
        original.flags.writeable = False
        height, width = original.shape[:2]
        for kind, level in VALIDATION_LEVELS.items():
            key = (row.image_id, kind, level)
            noisy, seed, digest = replay_noise(original, key, config, references)
            noisy.flags.writeable = False
            identity = {
                "image_id": row.image_id, "filename": row.filename, "class_name": row.class_name,
                "width": width, "height": height, "noise_type": kind, "noise_level": level,
                "seed": seed, "repetition_index": 0,
            }
            scores = _score(original, noisy, settings, checks)
            conditions.append((identity, noisy, digest, scores))

    # İlk gürültülü örnek her sabit parametre kümesi için bir kez ısınmada kullanılır.
    representative = conditions[0][1]
    warmups = {
        name: _warm_up(prepare_filter(representative, name, filters[name]), benchmark["warmup_runs"])
        for name in FILTER_NAMES
    }
    measured = []
    for index, (_, noisy, _, _) in enumerate(conditions):
        offset = index % len(FILTER_NAMES)
        order = FILTER_NAMES[offset:] + FILTER_NAMES[:offset]
        outputs = {}
        for name in order:
            call = prepare_filter(noisy, name, filters[name])
            outputs[name] = _measure_filter(call, noisy.shape, benchmark["timing_repetitions"])
        measured.append(outputs)

    quality, timing, examples = [], [], {}
    for (identity, noisy, digest, baseline), outputs in zip(conditions, measured, strict=True):
        original = originals[identity["image_id"]]
        if (hashlib.sha256(noisy.tobytes()).hexdigest() != digest
                or not np.array_equal(original, snapshots[identity["image_id"]])):
            raise RuntimeError("Ölçüm sırasında bir girdi değişti.")
        quality.append({
            **identity, "method": "noisy", "filter_parameters": "", **baseline,
            **dict.fromkeys(IMPROVEMENTS, 0.0), "time_median_ms": None,
            "time_ms_per_megapixel": None,
        })
        for position, (name, (result, stats)) in enumerate(outputs.items(), 1):
            method = {**identity, "method": name,
                      "filter_parameters": json.dumps(filters[name], sort_keys=True)}
            timing.append({**method, "order_position": position, **stats})
            scores = _score(original, result, settings, checks)
            quality.append({
                **method, **scores, **calculate_quality_improvement(baseline, scores),
                "time_median_ms": stats["time_median_ms"],
                "time_ms_per_megapixel": stats["time_ms_per_megapixel"],
            })
        if identity["class_name"] in ("airplane", "harbor"):
            examples[identity["class_name"], identity["noise_type"]] = {
                "original": original, "noisy": noisy,
                **{name: outputs[name][0] for name in FILTER_NAMES},
            }
    checks.update(matched_noisy_inputs=len(conditions), consistent_repeat_groups=len(timing),
                  unchanged_inputs=True, warmups_by_filter=warmups)
    return pd.DataFrame(quality), pd.DataFrame(timing), examples, checks


def _metric_means(group):
    """Eksik veya sonsuz değerleri sessizce ortalamadan dışlamaz."""
    values = {}
    for field in ("mse", "psnr_db", "ssim", *IMPROVEMENTS):
        name = f"mean_{field}"
        column = group[field]
        value = float("nan") if column.isna().any() else mean(column.tolist())
        if np.isfinite(value):
            values[name] = value
        else:
            values[name] = None
            status = "undefined"
            if np.isinf(value):
                status = "positive_infinity" if value > 0 else "negative_infinity"
            values[name + "_status"] = status
    return values


def _improvement_counts(group):
    return {
        field: {
            "positive": int((group[field] > 0).sum()),
            "negative": int((group[field] < 0).sum()),
            "zero": int((group[field] == 0).sum()),
            "undefined": int(group[field].isna().sum()),
        }
        for field in IMPROVEMENTS
    }


def save_quality_results(metrics, config, quality, timing, checks):
    """Her görüntüye aynı ağırlığı verir ve ham tekrarları ayrı tabloda tutar."""
    filtered = quality[quality.method != "noisy"]
    inputs = quality[quality.method == "noisy"]
    repetitions = [col for col in timing if col.startswith("time_run_")]
    counts = {
        "original_images": int(inputs.image_id.nunique()),
        "noisy_images": int(inputs.seed.nunique()), "noisy_evaluations": len(inputs),
        "filtered_evaluations": len(filtered), "quality_evaluations": len(quality),
        "timing_groups": len(timing), "timing_measurements": int(timing[repetitions].count().sum()),
        "warmup_calls": sum(checks["warmups_by_filter"].values()),
    }
    keys = ["image_id", "noise_type", "method"]
    expected = {(image_id, kind, method) for image_id in inputs.image_id.unique()
                for kind in VALIDATION_LEVELS for method in ("noisy", *FILTER_NAMES)}
    if (counts["original_images"] != len(EXAMPLES) or counts["noisy_images"] != len(inputs)
            or len(quality) != len(expected)
            or set(quality[keys].itertuples(index=False, name=None)) != expected
            or not filtered[keys].reset_index(drop=True).equals(timing[keys])
            or counts["timing_measurements"] != len(filtered) * config["benchmark"]["timing_repetitions"]):
        raise ValueError("Kalite veya süre ölçümleri eksik ya da tekrarlı.")

    groups = []
    for kind in VALIDATION_LEVELS:
        for method in ("noisy", *FILTER_NAMES):
            group = quality[(quality.noise_type == kind) & (quality.method == method)]
            record = {"noise_type": kind, "method": method, "images": len(group), **_metric_means(group)}
            if method != "noisy":
                record["improvement_counts"] = _improvement_counts(group)
                record["median_time_ms"] = float(group.time_median_ms.median())
            groups.append(record)

    summary = {
        "scope": "Five pilot images only", "reference": "original RGB uint8",
        "metrics": ["mse", "psnr_db", "ssim"], "data_range": config["metrics"]["data_range"],
        "ssim": {**config["metrics"]["ssim"], **SSIM_CONSTANTS},
        "filter_parameters": config["filters"], "benchmark": config["benchmark"],
        "base_seed": config["random_seed"], "repetition_index": 0,
        "images": inputs.drop_duplicates("image_id")[
            ["image_id", "filename", "class_name", "width", "height"]
        ].to_dict("records"),
        "noise_conditions": VALIDATION_LEVELS, "counts": counts,
        "by_noise_and_method": groups,
        "median_time_ms_by_filter": timing.groupby("method").time_median_ms.median().to_dict(),
        "improvement_counts": _improvement_counts(filtered),
        "validation": {"passed": True, **checks}, "errors": [],
    }
    metrics.mkdir(parents=True, exist_ok=True)
    quality.to_csv(metrics / "quality_metrics_validation.csv", index=False)
    timing.to_csv(metrics / "timing_validation.csv", index=False)
    (metrics / "quality_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


BASELINE_ID = "baseline_v1"
CONDITION = ["image_id", "noise_type", "noise_level"]
METHOD_KEY = [*CONDITION, "method"]


def check_pilot_split(pilot, evaluation, excluded, inventory, seed):
    """Yalnızca kayıtları okur. Değerlendirme görüntülerini açmadan ayrımı denetler."""
    combined = pd.concat([pilot, evaluation, excluded])[SAMPLE_COLUMNS]
    recorded = inventory[SAMPLE_COLUMNS].sort_values("image_id", ignore_index=True)
    if (not combined.image_id.is_unique or not combined.relative_path.is_unique
            or not combined.sort_values("image_id", ignore_index=True).equals(recorded)):
        raise ValueError("Deney listelerinde eksik veya çakışan kayıt var.")
    if (len(pilot) != 105 or pilot.class_name.nunique() != 21
            or not pilot.class_name.value_counts().eq(5).all()
            or not pilot.equals(select_samples(inventory, 5, seed))):
        raise ValueError("Pilot seçimi envanterden aynı sırada üretilemedi.")


def load_pilot_baseline(root, config):
    """Önceki aşamalardaki sabit ayarları ve pilot boyutlarını doğrular."""
    pilot, _, references = load_filter_pilot(root, config)
    samples = root / "data/samples"
    metrics = root / config["results_path"] / "metrics"
    inventory = pd.read_csv(metrics / "dataset_inventory.csv")
    check_pilot_split(pilot, pd.read_csv(samples / "evaluation_samples.csv"),
                      pd.read_csv(samples / "excluded_samples.csv"), inventory, config["random_seed"])
    previous = json.loads((metrics / "quality_summary.json").read_text(encoding="utf-8"))
    if (config["image_mode"] != "RGB" or config["random_seed"] != previous["base_seed"]
            or previous["repetition_index"] != 0 or not previous["validation"]["passed"]
            or config["filters"] != previous["filter_parameters"]
            or config["benchmark"] != previous["benchmark"]
            or config["metrics"]["data_range"] != previous["data_range"]
            or {**config["metrics"]["ssim"], **SSIM_CONSTANTS} != previous["ssim"]):
        raise ValueError("baseline_v1 ayarları Aşama 5 ile uyuşmuyor.")
    expected = {(image_id, kind, level) for image_id in pilot.image_id
                for kind, values in noise_levels(config).items() for level in values}
    if set(references) != expected or len({seed for seed, _ in references.values()}) != len(expected):
        raise ValueError("Aşama 3 koşulları eksik veya tohumlar tekrarlı.")
    dimensions = inventory[["image_id", "width", "height"]]
    return pilot.merge(dimensions, validate="one_to_one"), references


def write_json(path, data):
    """Tam yazılmış dosyayı tek adımda yayımlar."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _pilot_image(root, row, index, config, references, checks):
    """Tek özgün görüntünün tüm koşullarını tamamlar ve yalnızca ölçümleri döndürür."""
    original = read_image(root / row.relative_path)
    if original.dtype != np.uint8 or original.shape != (row.height, row.width, 3):
        raise ValueError(f"RGB türü veya boyut envanterle uyuşmuyor: {row.filename}")
    original.flags.writeable = False
    snapshot = original.copy()
    params, benchmark = config["filters"], config["benchmark"]
    settings = config["metrics"]
    quality, timing = [], []
    condition_index = 0
    for kind, levels in noise_levels(config).items():
        for level in levels:
            key = (row.image_id, kind, level)
            noisy, seed, digest = replay_noise(original, key, config, references)
            noisy.flags.writeable = False
            if not checks["warmups_by_filter"]:
                for name in FILTER_NAMES:
                    call = prepare_filter(noisy, name, params[name])
                    checks["warmups_by_filter"][name] = _warm_up(call, benchmark["warmup_runs"])
            identity = {
                "image_id": row.image_id, "filename": row.filename, "class_name": row.class_name,
                "width": row.width, "height": row.height, "noise_type": kind, "noise_level": level,
                "seed": str(seed), "repetition_index": 0,
            }
            baseline = _score(original, noisy, settings, checks)
            quality.append({
                **identity, "method": "noisy", "filter_parameters": "", **baseline,
                **dict.fromkeys(IMPROVEMENTS, 0.0), "time_median_ms": None,
                "time_ms_per_megapixel": None, "baseline_id": BASELINE_ID,
            })

            # Her seviyede sıra görüntü başına bir adım kayar.
            offset = (index + condition_index) % len(FILTER_NAMES)
            condition_index += 1
            order = FILTER_NAMES[offset:] + FILTER_NAMES[:offset]
            outputs = {}
            for name in order:
                call = prepare_filter(noisy, name, params[name])
                outputs[name] = _measure_filter(call, noisy.shape, benchmark["timing_repetitions"])
            if hashlib.sha256(noisy.tobytes()).hexdigest() != digest:
                raise RuntimeError(f"Gürültülü girdi değişti: {key}")
            for position, (name, (result, stats)) in enumerate(outputs.items(), 1):
                method = {**identity, "method": name,
                          "filter_parameters": json.dumps(params[name], sort_keys=True)}
                timing.append({**method, "order_position": position, **stats,
                               "baseline_id": BASELINE_ID})
                scores = _score(original, result, settings, checks)
                quality.append({
                    **method, **scores, **calculate_quality_improvement(baseline, scores),
                    "time_median_ms": stats["time_median_ms"],
                    "time_ms_per_megapixel": stats["time_ms_per_megapixel"],
                    "baseline_id": BASELINE_ID,
                })
    if not np.array_equal(original, snapshot):
        raise RuntimeError(f"Özgün girdi değişti: {row.filename}")
    return quality, timing


def run_pilot_experiments(root, config, pilot, references, checkpoints):
    """Her görüntüden sonra güvenli ara kayıt alır. Eski oturum satırlarını eklemez."""
    checkpoints.mkdir(parents=True, exist_ok=True)
    checks = {"warmups_by_filter": {}, "psnr_opencv_matches": 0, "max_psnr_difference_db": 0.0}
    quality, timing = [], []
    start = time.perf_counter()
    with benchmark_settings(config["benchmark"]):
        for index, row in enumerate(pilot.itertuples()):
            scores, durations = _pilot_image(root, row, index, config, references, checks)
            write_json(checkpoints / f"{row.image_id}.json", {"quality": scores, "timing": durations})
            quality.extend(scores)
            timing.extend(durations)
            done = index + 1
            elapsed = time.perf_counter() - start
            remaining = elapsed * (len(pilot) - done) / done
            print(f"Processing image {done}/{len(pilot)} | Noise conditions completed "
                  f"{len(quality) // 4}/{len(references)} | Elapsed {elapsed:.1f}s | "
                  f"Estimated remaining {remaining:.1f}s", flush=True)
    checks["experiment_seconds"] = time.perf_counter() - start
    return pd.DataFrame(quality), pd.DataFrame(timing), checks


def validate_pilot_results(quality, timing, pilot, config, references):
    """Tüm yöntemleri, eşleşmeleri ve süre dağılımlarını beklenen anahtarlarla denetler."""
    expected = {(row.image_id, kind, level) for row in pilot.itertuples()
                for kind, levels in noise_levels(config).items() for level in levels}
    for table, methods in [(quality, ("noisy", *FILTER_NAMES)), (timing, FILTER_NAMES)]:
        keys = set(table[METHOD_KEY].itertuples(index=False, name=None))
        if len(keys) != len(table) or keys != {(*key, m) for key in expected for m in methods}:
            raise ValueError("Eksik veya yinelenen deney anahtarı.")
        if not table.repetition_index.eq(0).all() or not table.baseline_id.eq(BASELINE_ID).all():
            raise ValueError("Deney kimliği veya tekrar indeksi geçersiz.")
    noisy = quality[quality.method == "noisy"]
    filtered = quality[quality.method != "noisy"]
    time_fields = ["time_median_ms", "time_ms_per_megapixel"]
    if (not noisy[time_fields].isna().all().all() or not noisy[list(IMPROVEMENTS)].eq(0).all().all()
            or noisy.seed.nunique() != len(expected)):
        raise ValueError("Gürültülü referans kayıtları geçersiz.")
    baseline = {tuple(getattr(row, k) for k in CONDITION): row for row in noisy.itertuples()}
    images = {row.image_id: row for row in pilot.itertuples()}
    for row in quality.itertuples():
        key = (row.image_id, row.noise_type, row.noise_level)
        source = images[row.image_id]
        if (str(row.seed) != str(references[key][0])
                or (row.filename, row.class_name, row.width, row.height)
                != (source.filename, source.class_name, source.width, source.height)):
            raise ValueError(f"Girdi veya tohum uyuşmuyor: {key}")
        if row.method == "noisy":
            continue
        if json.loads(row.filter_parameters) != config["filters"][row.method]:
            raise ValueError("Filtre ayarları uyuşmuyor.")
        changes = calculate_quality_improvement(baseline[key]._asdict(), row._asdict())
        for field, value in changes.items():
            if not np.isclose(getattr(row, field), value, atol=1e-12, rtol=1e-12):
                raise ValueError(f"Yanlış referans veya değişim: {key}, {field}")

    shared = [c for c in timing.columns if c in quality.columns]
    if not filtered[shared].sort_values(METHOD_KEY, ignore_index=True).equals(
            timing[shared].sort_values(METHOD_KEY, ignore_index=True)):
        raise ValueError("Kalite ve süre satırları eşleşmiyor.")
    repetitions = config["benchmark"]["timing_repetitions"]
    raw = timing[[f"time_run_{i+1}_ms" for i in range(repetitions)]].to_numpy()
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Ham süre geçersiz.")
    stats = {
        "time_median_ms": np.median(raw, axis=1), "time_mean_ms": raw.mean(axis=1),
        "time_std_ms": raw.std(axis=1, ddof=0), "time_min_ms": raw.min(axis=1),
        "time_max_ms": raw.max(axis=1),
        "time_ms_per_megapixel": np.median(raw, axis=1) * 1e6 / (timing.width * timing.height),
    }
    for field, values in stats.items():
        if not np.allclose(timing[field], values, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Süre istatistiği uyuşmuyor: {field}")
    positions = timing.groupby(["noise_type", "noise_level", "method", "order_position"]).size()
    if (not timing.groupby(CONDITION).order_position.nunique().eq(3).all()
            or not timing.order_position.isin([1, 2, 3]).all()
            or (len(pilot) % 3 == 0 and not positions.eq(len(pilot) // 3).all())):
        raise ValueError("Filtre sıralaması dengeli değil.")
    return {
        "original_images": len(pilot), "classes": int(pilot.class_name.nunique()),
        "noisy_images": int(noisy.seed.nunique()), "noisy_evaluations": len(noisy),
        "filtered_evaluations": len(filtered), "quality_evaluations": len(quality),
        "timing_groups": len(timing), "timing_measurements": int(raw.size),
        "by_filter": {name: {"evaluations": len(group), "timing_measurements": len(group)*repetitions}
                      for name, group in timing.groupby("method")},
        "by_noise_type": {kind: {"noisy_evaluations": int(group.method.eq("noisy").sum()),
                                 "filtered_evaluations": int(group.method.ne("noisy").sum()),
                                 "quality_evaluations": len(group)}
                          for kind, group in quality.groupby("noise_type")},
        "order_counts_by_level": positions.rename("count").reset_index().to_dict("records"),
    }


def cross_validate_stage5(quality, previous_path, tolerance=1e-10):
    """Tohumları metin olarak karşılaştırır. Donanıma bağlı süreleri kapsam dışında tutar."""
    previous = pd.read_csv(previous_path, dtype=str, keep_default_na=False)
    fields = ["mse", "psnr_db", "ssim", *IMPROVEMENTS]
    errors = []
    maxima = dict.fromkeys(fields, 0.0)

    def records(table):
        data = {}
        for row in table.itertuples():
            key = (row.image_id, row.noise_type, float(row.noise_level), row.method)
            if key in data:
                errors.append({"key": key, "problem": "duplicate"})
            data[key] = row
        return data

    stored = records(previous)
    subset = quality[quality.filename.isin(EXAMPLES.values())
                     & quality.noise_level.eq(quality.noise_type.map(VALIDATION_LEVELS))]
    current = records(subset)
    for key in sorted(set(stored) ^ set(current)):
        errors.append({"key": key, "problem": "unmatched"})
    matches = 0
    for key in sorted(set(stored) & set(current)):
        old, new = stored[key], current[key]
        differences = []
        if old.seed != str(new.seed):
            differences.append("seed")
        if json.loads(old.filter_parameters or "null") != json.loads(new.filter_parameters or "null"):
            differences.append("filter_parameters")
        for field in fields:
            before, after = float(getattr(old, field)), float(getattr(new, field))
            difference = abs(before - after)
            maxima[field] = max(maxima[field], difference)
            if not np.isclose(before, after, atol=tolerance, rtol=0):
                differences.append(field)
        if differences:
            errors.append({"key": key, "fields": differences})
        else:
            matches += 1
    expected = len(EXAMPLES) * len(VALIDATION_LEVELS) * (1 + len(FILTER_NAMES))
    return {
        "expected_rows": expected, "stage5_rows": len(previous), "pilot_rows": len(subset),
        "matched_rows": matches, "absolute_tolerance": tolerance, "relative_tolerance": 0,
        "max_absolute_differences": maxima, "exact_fields": [*METHOD_KEY, "seed", "filter_parameters"],
        "times_compared": False, "errors": errors, "passed": matches == expected and not errors,
    }
