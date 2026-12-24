"""Pilot görüntülerde sabit gürültü ile tekrarlanabilir parametre taraması yapar."""

import hashlib
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import cv2
import numpy as np
import pandas as pd
import skimage

from . import experiments as exp
from .dataset import read_image
from .filters import FILTER_NAMES, apply_filter
from .metrics import SSIM_CONSTANTS, calculate_quality_improvement, calculate_quality_metrics


LEVEL = ["noise_type", "noise_level"]
GROUP = [*LEVEL, "filter_name"]
KEY = ["image_id", *LEVEL, "parameter_id"]
SCORES = ["mse", "psnr_db", "ssim"]
MEASURES = [*SCORES, *exp.IMPROVEMENTS]


def parameter_grid(search, baseline):
    """Sıralı Kartezyen çarpım ile her aday için sabit bir kimlik oluşturur."""
    g, m, b = [search[name] for name in FILTER_NAMES]
    candidates = {
        "gaussian": [dict(kernel_size=k, sigma_x=s, sigma_y=s)
                     for k, s in product(g["kernel_sizes"], g["sigma_values"])],
        "median": [dict(kernel_size=k) for k in m["kernel_sizes"]],
        "bilateral": [dict(diameter=d, sigma_color=c, sigma_space=s)
                      for d, c, s in product(b["diameters"], b["sigma_color_values"],
                                            b["sigma_space_values"])],
    }
    rows = []
    for name, settings in candidates.items():
        for index, params in enumerate(settings, 1):
            rows.append({
                "parameter_id": f"{name[0].upper()}{index:03d}", "filter_name": name,
                "filter_parameters": json.dumps(params, sort_keys=True),
                "neighborhood_size": params.get("kernel_size", params.get("diameter")),
                "is_baseline": params == baseline[name], **params,
            })
    grid = pd.DataFrame(rows)
    if (not grid.parameter_id.is_unique or grid.duplicated(["filter_name", "filter_parameters"]).any()
            or grid.groupby("filter_name").size().to_dict()
            != {"gaussian": 24, "median": 4, "bilateral": 112}
            or not grid.groupby("filter_name").is_baseline.sum().eq(1).all()):
        raise ValueError("Aday sayıları, tekillik veya baseline parametreleri geçersiz.")
    return grid


def preflight(root):
    """Aşama 6 tablolarını ve önceki tohumları denetler, değerlendirme görüntüsü açmaz."""
    config, search = [json.loads((root / "config" / name).read_text(encoding="utf-8"))
                      for name in ("experiment_config.json", "optimization_config.json")]
    if (search["optimization_id"] != "grid_search_v1" or type(search["workers"]) is not int
            or not 1 <= search["workers"] <= 4):
        raise ValueError("grid_search_v1 için 1–4 çalışan süreç seçin.")
    pilot, references = exp.load_pilot_baseline(root, config)
    base = root / config["results_path"] / "pilot" / exp.BASELINE_ID
    saved = json.loads((base / "config/experiment_config_snapshot.json").read_text(encoding="utf-8"))
    metrics = base / "metrics"
    summary = json.loads((metrics / "pilot_summary.json").read_text(encoding="utf-8"))
    if (summary["status"] != "complete" or config["random_seed"] != 42
            or saved != {**config, "baseline_id": exp.BASELINE_ID, "repetition_index": 0,
                         "ssim_constants": SSIM_CONSTANTS}):
        raise ValueError("Aşama 6 tamamlanmamış veya yapılandırma uyuşmuyor.")
    quality, timing = [pd.read_csv(metrics / filename, dtype={"seed": str}, keep_default_na=False,
                                   na_values={"time_median_ms": [""], "time_ms_per_megapixel": [""]})
                       for filename in ("pilot_quality_metrics.csv", "pilot_timing.csv")]
    exp.validate_pilot_results(quality, timing, pilot, config, references)
    if len(quality) != 4200 or len(timing) != 3150:
        raise ValueError("Aşama 6 kayıt sayısı eksik.")
    return config, search, pilot, references, quality


def condition_list(config):
    return [(kind, level) for kind, levels in exp.noise_levels(config).items() for level in levels]


def candidate_list(grid):
    return [(r.parameter_id, r.filter_name, json.loads(r.filter_parameters))
            for r in grid.itertuples()]


def score_candidates(original, noisy, candidates, metrics_config, noisy_scores):
    """Adayların tamamı aynı diziyi okur. Tekrarlı süre ölçümü burada yapılmaz."""
    scores = []
    for pid, name, params in candidates:
        output = apply_filter(noisy, name, params)
        values = calculate_quality_metrics(original, output, metrics_config)
        scores.append({"parameter_id": pid, "filter_name": name, **values,
                       **calculate_quality_improvement(noisy_scores, values)})
    return scores


def _worker_init():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if cv2.getNumThreads() != 1 or cv2.ocl.useOpenCL():
        raise RuntimeError("Çalışan süreçte OpenCV ayarları doğrulanamadı.")


def scan_image(root, sample, config, candidates, references):
    """Tek bir pilot dosyasını işler. Disk yazma işlemi ana sürece aittir."""
    start = time.perf_counter()
    original = read_image(root / sample["relative_path"])
    if original.dtype != np.uint8 or original.shape != (sample["height"], sample["width"], 3):
        raise ValueError("Pilot görüntüsünün boyutu veya türü değişmiş.")
    original.flags.writeable = False
    records, inputs = [], []
    for kind, level in condition_list(config):
        key = (sample["image_id"], kind, level)
        noisy, seed, digest = exp.replay_noise(original, key, config, references)
        noisy.flags.writeable = False
        baseline = calculate_quality_metrics(original, noisy, config["metrics"])
        scores = score_candidates(original, noisy, candidates, config["metrics"], baseline)
        if hashlib.sha256(noisy).hexdigest() != digest:
            raise RuntimeError(f"Gürültülü girdi değişti: {key}")
        identity = {k: sample[k] for k in ("image_id", "filename", "class_name", "width", "height")}
        identity.update(noise_type=kind, noise_level=level, seed=str(seed), repetition_index=0,
                        noisy_sha256=digest, **{f"noisy_{k}": v for k, v in baseline.items()})
        records.extend({**identity, **scores_row} for scores_row in scores)
        inputs.append(noisy)
    return records, np.stack(inputs), time.perf_counter() - start


def signature(config, search, grid, pilot, references):
    """Ayarları, veri kimliklerini ve kütüphane sürümlerini aynı oturuma bağlar."""
    data = [config, search, SSIM_CONSTANTS, 0, candidate_list(grid), pilot.to_dict("records"),
            sorted(references.items()), cv2.__version__, np.__version__, skimage.__version__]
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_records(rows, sample, conditions, candidates, references):
    """Her koşulda bütün adayları birer kez, doğru sıra ve tohumla bekler."""
    if len(rows) != len(conditions) * len(candidates):
        raise ValueError("Eksik veya fazla parametre kaydı.")
    for index, row in enumerate(rows):
        condition_index, candidate_index = divmod(index, len(candidates))
        kind, level = conditions[condition_index]
        pid, name, _ = candidates[candidate_index]
        seed, digest = references[sample["image_id"], kind, level]
        if (row["image_id"] != sample["image_id"] or row["parameter_id"] != pid
                or row["filter_name"] != name or row["noise_type"] != kind
                or row["noise_level"] != level or row["repetition_index"] != 0
                or row["seed"] != str(seed) or row["noisy_sha256"] != digest):
            raise ValueError("Eksik, yinelenen veya yanlış parametre kaydı.")
    numeric = [*MEASURES, *("noisy_" + field for field in SCORES)]
    if not np.isfinite([[row[f] for f in numeric] for row in rows]).all():
        raise ValueError("Geçersiz kalite ölçümü.")


def save_checkpoint(path, fingerprint, rows, inputs, seconds):
    """Ölçümler ve seri benchmark girdileri tek dosyada atomik olarak yayımlanır."""
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, fingerprint=fingerprint, rows=np.frombuffer(payload, dtype=np.uint8),
                 checksum=hashlib.sha256(payload).hexdigest(), inputs=inputs, seconds=seconds)
    temp.replace(path)


def read_checkpoint(path, fingerprint, sample, conditions, candidates, references):
    """Eksik veya eski bir ara kayıt varsa tarama bu görüntüyü tekrar işler."""
    try:
        # Kesilmiş bir NPZ açılırken NumPy hata verse bile dosya tanıtıcısı kapanır.
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as saved:
            if saved["fingerprint"].item() != fingerprint:
                return None
            payload = saved["rows"].tobytes()
            if hashlib.sha256(payload).hexdigest() != saved["checksum"].item():
                return None
            rows = json.loads(payload)
            check_records(rows, sample, conditions, candidates, references)
            inputs = saved["inputs"]
            if (inputs.shape != (len(conditions), sample["height"], sample["width"], 3)
                    or inputs.dtype != np.uint8):
                return None
            for array, (kind, level) in zip(inputs, conditions):
                if hashlib.sha256(array).hexdigest() != references[sample["image_id"], kind, level][1]:
                    return None
            return rows, inputs, float(saved["seconds"])
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
        return None


def compare_serial(root, sample, config, candidates, rows, inputs):
    """İlk koşulda üç aileden örnekleri, aynı piksel dizileriyle seri olarak denetler."""
    original = read_image(root / sample["relative_path"])
    subset = [next(item for item in candidates if item[1] == name) for name in FILTER_NAMES]
    baseline = {k: rows[0]["noisy_" + k] for k in SCORES}
    with exp.benchmark_settings(config["benchmark"]):
        serial = score_candidates(original, inputs[0], subset, config["metrics"], baseline)
    first = {r["parameter_id"]: r for r in rows[:len(candidates)]}
    if any(any(row[k] != first[row["parameter_id"]][k] for k in MEASURES) for row in serial):
        raise RuntimeError("Seri ve paralel örnek sonuçları farklı.")
    return [row["parameter_id"] for row in serial]


def run_search(root, output, config, search, pilot, grid, references):
    """İlk beş görüntüyü taramaya dahil eder. Sadece eksik işleri havuza gönderir."""
    start = time.perf_counter()
    workers = search["workers"]
    conditions, candidates = condition_list(config), candidate_list(grid)
    fingerprint = signature(config, search, grid, pilot, references)
    folder = output / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / "progress.json"
    previous = {}
    if metadata.is_file():
        try:
            previous = json.loads(metadata.read_text(encoding="utf-8"))
        except ValueError:
            # Bozuk ilerleme sayacından bağımsız olarak her görüntüyü denetle.
            previous = {}
        if not isinstance(previous, dict) or previous.get("signature") != fingerprint:
            previous = {}
    pending = []
    for sample in pilot.to_dict("records"):
        path = folder / (sample["image_id"] + ".npz")
        if read_checkpoint(path, fingerprint, sample, conditions, candidates, references) is None:
            pending.append(sample)
    count = len(pilot) - len(pending)
    unit = len(conditions) * len(grid)
    report = {"signature": fingerprint, "workers": workers, "resumed_images": count,
              "serial_check": previous.get("serial_check"), "estimate": previous.get("estimate"),
              "completed_images": count}
    print(f"Valid checkpoints: {count}/{len(pilot)}", flush=True)
    if not pending:
        if report["serial_check"] and previous.get("completed_images") == count:
            return previous
        sample = pilot.iloc[0].to_dict()
        path = folder / (sample["image_id"] + ".npz")
        rows, inputs, _ = read_checkpoint(path, fingerprint, sample, conditions, candidates, references)
        report["serial_check"] = compare_serial(root, sample, config, candidates, rows, inputs)
        exp.write_json(metadata, report)
        return report
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        futures = {}

        def submit(sample):
            refs = {(sample["image_id"], *key): references[sample["image_id"], *key]
                    for key in conditions}
            job = pool.submit(scan_image, root, sample, config, candidates, refs)
            futures[job] = sample

        # İlk grup bitmeden daha sonraki görüntüleri başlatma.
        for batch in (pending[:5], pending[5:]):
            remaining = iter(batch)
            for _ in range(min(workers, len(batch))):
                submit(next(remaining))
            while futures:
                job = next(as_completed(futures))
                sample = futures.pop(job)
                rows, inputs, seconds = job.result()
                check_records(rows, sample, conditions, candidates, references)
                if not report["serial_check"]:
                    report["serial_check"] = compare_serial(root, sample, config, candidates, rows, inputs)
                save_checkpoint(folder / (sample["image_id"] + ".npz"), fingerprint, rows, inputs, seconds)
                count += 1
                elapsed = time.perf_counter() - start
                done = count - report["resumed_images"]
                left = elapsed * (len(pilot) - count) / done
                report.update(completed_images=count, elapsed_seconds=elapsed)
                if done == 5 and not report["estimate"]:
                    report["estimate"] = {"images": done, "evaluations": unit*done,
                                          "seconds": elapsed, "estimated_total_seconds": elapsed+left}
                    print(f"Five-image estimate: {elapsed:.2f}s for 5, {elapsed+left:.2f}s total",
                          flush=True)
                exp.write_json(metadata, report)
                print(f"Image {count}/{len(pilot)} | Evaluations {unit*count}/{unit*len(pilot)} | "
                      f"{count/len(pilot):.2%} | Elapsed {elapsed:.1f}s | ETA {left:.1f}s", flush=True)
                item = next(remaining, None)
                if item is not None:
                    submit(item)
    report["search_seconds"] = time.perf_counter() - start
    exp.write_json(metadata, report)
    return report
