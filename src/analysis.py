"""Görüntü, sınıf ve veri seti düzeyinde tanımlayıcı istatistikleri hesaplar."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.measure import shannon_entropy

from .dataset import read_image


LOWER_THRESHOLD = 100
UPPER_THRESHOLD = 200
COLORS = ("red", "green", "blue")


def image_statistics(rgb: np.ndarray) -> dict:
    """Parlaklık ve kenarları gri düzeyde, renk istatistiklerini RGB'de ölçer."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, LOWER_THRESHOLD, UPPER_THRESHOLD)
    stats = {
        "min_intensity": int(gray.min()),
        "max_intensity": int(gray.max()),
        "mean_intensity": float(gray.mean()),
        "std_intensity": float(gray.std()),
        "median_intensity": float(np.median(gray)),
        "shannon_entropy": float(shannon_entropy(gray, base=2)),
        "edge_density": cv2.countNonZero(edges) / gray.size,
    }
    for i, color in enumerate(COLORS):
        stats[f"{color}_mean"] = float(rgb[:, :, i].mean())
        stats[f"{color}_std"] = float(rgb[:, :, i].std())
    return stats


def analyze_images(inventory: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Görüntüleri bellekte biriktirmeden ölçer ve kanal histogramlarını toplar."""
    readable = inventory[inventory.is_readable]
    if readable.empty:
        raise ValueError("Analiz için okunabilir görüntü bulunamadı.")
    counts = np.zeros((3, 256), dtype=np.int64)
    rows = []
    for index, row in enumerate(readable.itertuples(), 1):
        if index == 1 or index % 100 == 0 or index == len(readable):
            print(f"Processing image {index}/{len(readable)}", flush=True)
        image = read_image(root / row.relative_path)
        if image.dtype != np.uint8 or row.channels != 3:
            raise ValueError(f"8 bit RGB görüntü bekleniyor: {row.relative_path}")
        stats = image_statistics(image)
        rows.append({"image_id": row.image_id, "class_name": row.class_name, **stats})
        for i in range(3):
            counts[i] += np.bincount(image[:, :, i].ravel(), minlength=256)
    return pd.DataFrame(rows), counts


def class_statistics(inventory: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Okunamayan dosyaları toplamda tutar, ortalamalara katmaz."""
    classes = inventory.groupby("class_name").agg(
        total_images=("image_id", "size"),
        readable_images=("is_readable", "sum"),
        min_width=("width", "min"), max_width=("width", "max"),
        min_height=("height", "min"), max_height=("height", "max"),
    )
    means = stats.groupby("class_name").agg(
        mean_intensity=("mean_intensity", "mean"),
        std_mean_intensity=("mean_intensity", lambda values: values.std(ddof=0)),
        mean_contrast=("std_intensity", "mean"),
        mean_entropy=("shannon_entropy", "mean"),
        mean_edge_density=("edge_density", "mean"),
        mean_red=("red_mean", "mean"),
        mean_green=("green_mean", "mean"),
        mean_blue=("blue_mean", "mean"),
    )
    return classes.join(means).reset_index()


def overall_statistics(stats: pd.DataFrame, counts: np.ndarray) -> dict:
    """Görüntü başına özetleri ve piksel ağırlıklı kanal ortalamalarını verir."""
    summaries = {}
    for name in ("mean_intensity", "std_intensity", "shannon_entropy", "edge_density"):
        values = stats[name]
        summaries[name] = {
            "mean": float(values.mean()), "std": float(values.std(ddof=0)),
            "min": float(values.min()), "max": float(values.max()),
            "median": float(values.median()),
        }
    return {
        "image_statistics": summaries,
        "min_intensity": int(stats.min_intensity.min()),
        "max_intensity": int(stats.max_intensity.max()),
        "pixel_count": int(counts[0].sum()),
        "pixel_weighted_rgb_means": {
            name: float(np.average(np.arange(256), weights=counts[i]))
            for i, name in enumerate(COLORS)
        },
        "canny_thresholds": [LOWER_THRESHOLD, UPPER_THRESHOLD],
        "entropy_base": 2,
    }


def save_tables(results: Path, samples: Path, inventory: pd.DataFrame, stats: pd.DataFrame,
                classes: pd.DataFrame, summary: dict, pilot: pd.DataFrame) -> None:
    """Örneklemi dosya kopyalamadan işaretler, tabloları ve JSON özetini yazar."""
    metrics = results / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    samples.mkdir(parents=True, exist_ok=True)
    inventory = inventory.assign(is_pilot=inventory.image_id.isin(pilot.image_id))
    inventory.to_csv(metrics / "dataset_inventory.csv", index=False)
    stats.to_csv(metrics / "image_statistics.csv", index=False)
    classes.to_csv(metrics / "class_statistics.csv", index=False)
    pilot.to_csv(samples / "pilot_samples.csv", index=False)
    (metrics / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


# Değişimler için birim başına mutlak sıfır toleransı.
CHANGE_TOLERANCE = 1e-12
CHANGE_LABELS = (
    "Both improved", "Both degraded", "PSNR improved, SSIM degraded",
    "PSNR degraded, SSIM improved", "Unchanged or mixed with zero",
)
LEVEL_KEYS = ["noise_type", "noise_level"]


def classify_improvements(quality, tolerance=CHANGE_TOLERANCE):
    """Filtrelerin işaretlerini yalnızca eşleşen gürültülü koşula göre sınıflandırır."""
    filtered = quality[quality.method != "noisy"].copy()
    psnr, ssim = filtered.delta_psnr_db, filtered.delta_ssim
    if psnr.isna().any() or ssim.isna().any():
        raise ValueError("Tanımsız değişim sınıflandırılamaz.")
    p_up, p_down = psnr > tolerance, psnr < -tolerance
    s_up, s_down = ssim > tolerance, ssim < -tolerance
    filtered["change_category"] = np.select(
        [p_up & s_up, p_down & s_down, p_up & s_down, p_down & s_up],
        CHANGE_LABELS[:4], default=CHANGE_LABELS[-1],
    )
    filtered["psnr_improved"] = p_up
    filtered["ssim_improved"] = s_up
    filtered["joint_improved"] = p_up & s_up
    filtered["psnr_degraded"] = p_down
    filtered["ssim_degraded"] = s_down
    filtered["metric_disagreement"] = (p_up & s_down) | (p_down & s_up)
    return filtered


def pilot_statistics(quality, filtered, keys):
    """Görüntüleri eşit ağırlıkla özetler. Her satırda yalnızca bir süre medyanı vardır."""
    table = quality.rename(columns={"time_median_ms": "time_ms"})
    groups = table.groupby(keys, sort=True)
    fields = ["mse", "psnr_db", "ssim", "delta_psnr_db", "delta_ssim",
              "mse_reduction_percent", "time_ms", "time_ms_per_megapixel"]
    values = groups[fields]
    parts = [
        groups.size().rename("sample_count"),
        values.mean().add_prefix("mean_"), values.median().add_prefix("median_"),
        values.std(ddof=1).add_prefix("std_"),
        values.quantile(0.25).add_prefix("q1_"), values.quantile(0.75).add_prefix("q3_"),
    ]
    rates = {
        "psnr_improvement": "psnr_improved", "ssim_improvement": "ssim_improved",
        "joint_improvement": "joint_improved", "psnr_degradation": "psnr_degraded",
        "ssim_degradation": "ssim_degraded", "metric_disagreement": "metric_disagreement",
    }
    flags = filtered.groupby(keys)[list(rates.values())]
    names = {flag: name for name, flag in rates.items()}
    parts.append(flags.sum().rename(columns=names).add_suffix("_count").astype("Int64"))
    parts.append(flags.mean().rename(columns=names).add_suffix("_rate"))
    return pd.concat(parts, axis=1).reset_index()


def _winners(group, field, maximum=True):
    """Tüm eşit yöntemleri saklar. Birinci gelen satıra öncelik vermez."""
    value = group[field].max() if maximum else group[field].min()
    tied = np.isclose(group[field], value, rtol=0, atol=CHANGE_TOLERANCE)
    return "|".join(sorted(group.loc[tied, "method"])), float(value)


def best_methods(quality, levels):
    """Seviye ortalamalarında filtreleri, tekil görüntülerde dört yöntemi karşılaştırır."""
    records = []
    for (kind, level), group in levels[levels.method != "noisy"].groupby(LEVEL_KEYS):
        record = {"scope": "noise_level", "noise_type": kind, "noise_level": level}
        for name, field, maximum in [
            ("best_psnr", "mean_psnr_db", True), ("best_ssim", "mean_ssim", True),
            ("best_mse", "mean_mse", False), ("fastest", "median_time_ms", False),
        ]:
            record[name + "_methods"], record[field] = _winners(group, field, maximum)
        records.append(record)
    for (kind, level, image_id), group in quality.groupby([*LEVEL_KEYS, "image_id"]):
        record = {"scope": "image", "noise_type": kind, "noise_level": level,
                  "image_id": image_id, "filename": group.filename.iloc[0],
                  "class_name": group.class_name.iloc[0]}
        record["best_psnr_methods"], record["psnr_db"] = _winners(group, "psnr_db")
        record["best_ssim_methods"], record["ssim"] = _winners(group, "ssim")
        records.append(record)
    return pd.DataFrame(records)


def pilot_tables(quality):
    """Seviye ve sınıf tablolarına gürültülü referansı da ekler."""
    filtered = classify_improvements(quality)
    level_keys = [*LEVEL_KEYS, "method"]
    levels = pilot_statistics(quality, filtered, level_keys)
    negative = filtered[filtered.psnr_degraded | filtered.ssim_degraded]
    return {
        "pilot_noise_level_summary": levels,
        "pilot_class_summary": pilot_statistics(quality, filtered, ["class_name", *level_keys]),
        "pilot_filter_summary": pilot_statistics(filtered, filtered, ["noise_type", "method"]),
        "pilot_negative_improvements": negative,
        "pilot_metric_disagreement": filtered[filtered.metric_disagreement],
        "pilot_best_methods": best_methods(quality, levels),
    }


def pilot_observations(quality, best):
    """Tüm sayımları ölçüm satırlarından üretir. Gürültü türlerini ayrı raporlar."""
    filtered = classify_improvements(quality)
    images = best[best.scope == "image"]
    observations = {}
    for kind, group in filtered.groupby("noise_type"):
        winners = images[images.noise_type == kind]
        observations[kind] = {
            "filtered_evaluations": len(group),
            "psnr_degraded": int(group.psnr_degraded.sum()),
            "ssim_degraded": int(group.ssim_degraded.sum()),
            "any_degradation": int((group.psnr_degraded | group.ssim_degraded).sum()),
            "disagreements": int(group.metric_disagreement.sum()),
            "categories": group.change_category.value_counts().reindex(
                CHANGE_LABELS, fill_value=0).to_dict(),
            "best_psnr": winners.best_psnr_methods.value_counts().to_dict(),
            "best_ssim": winners.best_ssim_methods.value_counts().to_dict(),
            "median_time_ms": group.groupby("method").time_median_ms.median().to_dict(),
        }
    return observations


# Aşama 9 yalnızca sabit Balanced seçimlerini ve gürültülü referansı kullanır.
FEATURES = ("shannon_entropy", "edge_density", "contrast", "mean_intensity")
EDGE_LEVELS = (("gaussian", 20), ("salt_pepper", 0.05))


def holm_adjust(p_values):
    """En küçük p değerinden başlayarak Holm düzeltmesini uygular."""
    values = np.asarray(p_values, dtype=float)
    order = values.argsort()
    adjusted = np.empty_like(values)
    factors = np.arange(len(values), 0, -1)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * factors))
    return adjusted


def win_shares(matrix):
    """Eşit en iyi sonuçlarda tek görüntünün payını kazananlara eşit dağıtır."""
    winners = matrix.sub(matrix.max(axis=1), axis=0).abs() <= CHANGE_TOLERANCE
    counts = winners.sum(axis=1)
    return winners.div(counts, axis=0).mean().to_dict(), int((counts > 1).sum())


def holm_log10(log_p):
    """Çok küçük olasılıklarda sıfıra yuvarlanmadan Holm düzeltmesi yapar."""
    values = np.asarray(log_p, dtype=float)
    order = values.argsort()
    adjusted = np.empty_like(values)
    factors = np.arange(len(values), 0, -1)
    adjusted[order] = np.minimum(0, np.maximum.accumulate(values[order]+np.log10(factors)))
    return adjusted


def paired_statistics(levels, quality):
    """Görüntü kimliğiyle eşleştirir. Her koşul ve metrik ayrı bir test ailesidir."""
    from itertools import combinations
    from scipy import stats
    from .filters import FILTER_NAMES

    names = list(FILTER_NAMES)
    fields = ["noise_type", "noise_level", "filter_name", "parameter_id", "sample_count",
              "mean_psnr_db", "std_psnr_db", "mean_ssim", "std_ssim", "median_time_ms",
              "psnr_improvement_rate", "ssim_improvement_rate", "psnr_degradation_rate",
              "ssim_degradation_rate", "degradation_rate"]
    descriptive = levels[fields].copy()
    n = descriptive.sample_count
    critical = stats.t.ppf(0.975, n-1) / np.sqrt(n)
    for metric in ("psnr_db", "ssim"):
        margin = critical * descriptive["std_"+metric]
        descriptive[metric+"_ci95_low"] = descriptive["mean_"+metric] - margin
        descriptive[metric+"_ci95_high"] = descriptive["mean_"+metric] + margin

    records, shares = [], []
    for (kind, level), block in quality.groupby(LEVEL_KEYS):
        for metric in ("psnr_db", "ssim"):
            matrix = block.pivot(index="image_id", columns="filter_name", values=metric)
            matrix = matrix[["noisy", *names]]
            if len(matrix) != 1994 or not np.isfinite(matrix.to_numpy()).all():
                raise ValueError("Eksik eşleştirilmiş ölçüm.")
            keys = dict(noise_type=kind, noise_level=level, metric=metric, sample_count=len(matrix))
            rates, ties = win_shares(matrix)
            shares.append({**keys, "ties": ties, **rates})
            test = stats.friedmanchisquare(*(matrix[name] for name in names))
            w = test.statistic / (len(matrix)*(len(names)-1))
            records.append({**keys, "record_type": "friedman", "statistic": test.statistic,
                            "kendall_w": w, "p_value": test.pvalue, "significant": test.pvalue < .05,
                            "log10_p": -test.statistic/(2*np.log(10))})
            if test.pvalue >= .05:
                continue
            pairs = []
            for left, right in combinations(names, 2):
                diff = matrix[left] - matrix[right]
                # Tam sıfırlar sıralamaya girmez. Bağlarda ortalama sıra kullanılır.
                result = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox",
                                        method="asymptotic", correction=False)
                log_p = (np.log(2) + stats.norm.logsf(abs(result.zstatistic))) / np.log(10)
                pairs.append({**keys, "record_type": "wilcoxon", "filter_a": left, "filter_b": right,
                              "statistic": result.statistic, "p_value": result.pvalue, "log10_p": log_p,
                              "nonzero_pairs": int(diff.ne(0).sum()), "mean_a_minus_b": diff.mean(),
                              "median_a_minus_b": diff.median()})
            adjusted = holm_adjust([row["p_value"] for row in pairs])
            adjusted_logs = holm_log10([row["log10_p"] for row in pairs])
            for row, p, log_p in zip(pairs, adjusted, adjusted_logs):
                records.append({**row, "p_holm": p, "log10_p_holm": log_p, "significant": p < .05})
    descriptive.insert(0, "record_type", "descriptive")
    return pd.concat([descriptive, pd.DataFrame(records)], ignore_index=True), shares


def class_performance(classes):
    """Üç filtreyi sınıf içindeki ortalama puanlara göre sıralar, eşitlikleri korur."""
    keys = [*LEVEL_KEYS, "class_name"]
    result = classes[keys + ["sample_count", "filter_name", "parameter_id", "mean_psnr_db",
                              "mean_ssim", "mean_delta_psnr_db", "mean_delta_ssim"]].copy()
    groups = result.groupby(keys)
    if (groups.ngroups != 210 or not groups.filter_name.nunique().eq(3).all()
            or len(result) != 630):
        raise ValueError("Sınıf ve filtre kapsamı eksik.")
    for label, metric in (("psnr", "mean_psnr_db"), ("ssim", "mean_ssim")):
        result[label+"_rank"] = groups[metric].rank(ascending=False, method="average")
        best = result[metric].eq(groups[metric].transform("max"))
        names = result[best].groupby(keys).filter_name.agg("|".join)
        result = result.join(names.rename("best_"+label+"_filter"), on=keys)
    return result.sort_values(keys + ["psnr_rank", "filter_name"])


def feature_correlations(quality, features):
    """Her gürültü koşulunda ve filtrede Spearman korelasyonlarını ayrı hesaplar."""
    from scipy.stats import spearmanr

    features = features.rename(columns={"std_intensity": "contrast"})
    filtered = quality[quality.selection_criterion == "balanced"]
    joined = filtered.merge(features[["image_id", *FEATURES]], on="image_id",
                            how="left", validate="many_to_one")
    if joined[list(FEATURES)].isna().any().any():
        raise ValueError("Eksik görüntü özelliği.")
    records = []
    for (kind, level, name), block in joined.groupby([*LEVEL_KEYS, "filter_name"]):
        gains = ["delta_psnr_db", "delta_ssim"]
        rho = spearmanr(block[[*FEATURES, *gains]], axis=0).statistic
        for i, feature in enumerate(FEATURES):
            for j, metric in enumerate(gains):
                records.append({"noise_type": kind, "noise_level": level, "filter_name": name,
                                "feature": feature, "metric": metric, "sample_count": len(block),
                                "spearman_rho": rho[i, len(FEATURES)+j]})
    return pd.DataFrame(records)


def sobel_magnitude(rgb):
    """Gri görüntünün 3×3 Sobel türevlerinden ölçeklenmemiş gradyan büyüklüğünü bulur."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def edge_metrics(reference, candidate):
    """Sabit haritalarda korelasyon tanımsızdır. MAE her zaman hesaplanır."""
    from scipy.stats import pearsonr

    mae = cv2.norm(reference, candidate, cv2.NORM_L1) / reference.size
    if np.ptp(reference) == 0 or np.ptp(candidate) == 0:
        return np.nan, mae
    corr = pearsonr(reference.ravel().astype(float), candidate.ravel().astype(float)).statistic
    return float(corr), mae


def edge_preservation(root, samples, quality, config, frozen):
    """Sınıf başına deterministik on örnekte iki koşulun gürültüsünü doğrulayıp kullanır."""
    from hashlib import sha256
    from .filters import apply_all_filters, FILTER_NAMES
    from .noise import generate_noisy_image, noise_seed

    seed = config["random_seed"]
    scores = [noise_seed(seed, uid, "edge_sample", 0) for uid in samples.image_id]
    sample = samples.assign(order_key=scores).sort_values(["order_key", "image_id"])
    sample = sample.groupby("class_name").head(10)
    if len(sample) != 210 or not sample.class_name.value_counts().eq(10).all():
        raise ValueError("Kenar alt örneklemi dengesiz.")
    choices = {(c["noise_type"], c["noise_level"]): c["filters"] for c in frozen["conditions"]}
    saved = quality[quality.image_id.isin(sample.image_id)].set_index(
        ["image_id", *LEVEL_KEYS, "filter_name"]).sort_index()
    records, examples = [], {}
    for row in sample.itertuples():
        original = read_image(root / row.relative_path)
        ref = sobel_magnitude(original)
        for kind, level in EDGE_LEVELS:
            key = row.image_id, kind, level
            expected = saved.loc[(*key, "noisy")]
            noisy = generate_noisy_image(original, *key, config)
            if (sha256(noisy).hexdigest() != expected.noisy_sha256
                    or str(noise_seed(seed, *key)) != expected.seed):
                raise ValueError("Aşama 8 ile gürültü eşleşmiyor.")
            params = {name: choices[kind, level][name]["balanced"] for name in FILTER_NAMES}
            outputs = apply_all_filters(noisy, {name: p["parameters"] for name, p in params.items()})
            images = {"original": original, "noisy": noisy, **outputs}
            maps = {"original": ref}
            for name in ("noisy", *FILTER_NAMES):
                pid = "noisy" if name == "noisy" else params[name]["parameter_id"]
                if saved.at[(*key, name), "parameter_id"] != pid:
                    raise ValueError("Parametre kimliği sabit seçimle eşleşmiyor.")
                maps[name] = sobel_magnitude(images[name])
                corr, mae = edge_metrics(ref, maps[name])
                records.append({"image_id": row.image_id, "filename": row.filename,
                                "class_name": row.class_name, "noise_type": kind,
                                "noise_level": level, "seed": expected.seed, "filter_name": name,
                                "parameter_id": pid, "gradient_pearson": corr, "gradient_mae": mae})
            if row.class_name in ("harbor", "forest"):
                examples.setdefault((row.class_name, kind), (row.filename, images, maps))
    return pd.DataFrame(records), examples
