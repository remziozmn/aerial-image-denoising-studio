"""Bağımsız örneklemde sabit pilot ayarlarıyla tekilleştirilmiş kalite taraması."""

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd
import skimage

from . import dataset, experiments as exp, optimization as opt
from .filters import FILTER_NAMES
from .noise import generate_noisy_image, noise_seed
from .optimization_report import CRITERIA, parameter_export


EVALUATION_ID = "independent_evaluation_v1"
PILOT_DIR = Path("results/optimization/grid_search_v1/metrics")
SNAPSHOTS = {
    "config/experiment_config.json": "experiment_config_snapshot.json",
    "config/optimized_parameters_v1.json": "optimized_parameters_snapshot.json",
    "data/samples/evaluation_samples.csv": "evaluation_samples_snapshot.csv",
}
WORKERS = 4


class Choice(NamedTuple):
    parameter_id: str
    filter_name: str
    parameters: dict
    roles: tuple


@dataclass
class Study:
    root: Path
    output: Path
    config: dict
    plan: dict
    samples: list
    manifest: dict

    @property
    def signature(self):
        return self.manifest["signature"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_hashes(root):
    return {name: digest((root / name).read_bytes()) for name in SNAPSHOTS}


def verify_snapshots(study):
    """Başlangıçta sabitlenen dosyaları ve özgünlerini yeniden karşılaştırır."""
    hashes = study.manifest["sha256"]
    if input_hashes(study.root) != hashes:
        raise ValueError("Deney girdileri değişti.")
    for name, snapshot in SNAPSHOTS.items():
        if digest((study.output / "config" / snapshot).read_bytes()) != hashes[name]:
            raise ValueError(f"Sabitlenmiş kopya değişti: {name}")


def validate_partitions(inventory, pilot, evaluation, excluded, groups):
    """Güncel RGB piksel eşleşmelerini üç kayıt listesiyle karşılaştırır."""
    exp.check_pilot_split(pilot, evaluation, excluded, inventory, 42)
    report = dataset.validate_dataset(inventory)
    if not report["matches_expected_counts"] or report["unreadable_files"]:
        raise ValueError("Görüntü envanteri beklenen sınıflarla uyuşmuyor.")
    if len(groups) != 1 or [Path(s).name for s in sorted(groups[0])] != [
            "airplane01.tif", "airplane02.tif"]:
        raise ValueError("Beklenmeyen piksel eşleşmesi.")
    expected = dataset.experiment_splits(inventory, pilot, groups)
    for saved, computed in zip((pilot, evaluation, excluded), expected):
        if not saved.equals(computed):
            raise ValueError("Deney ayrımı veya dosya sırası değişmiş.")
    counts = evaluation.class_name.value_counts().sort_index().to_dict()
    if (len(evaluation) != 1994 or counts.get("airplane") != 94 or len(counts) != 21
            or any(v != 95 for k, v in counts.items() if k != "airplane")
            or excluded.filename.tolist() != ["airplane02.tif"]):
        raise ValueError("Bağımsız örneklem dağılımı değişmiş.")
    overlaps = sum(bool(set(pilot.relative_path).intersection(g))
                   and bool(set(evaluation.relative_path).intersection(g)) for g in groups)
    if overlaps:
        raise ValueError("Pilot ile değerlendirme kümesinin pikselleri çakışıyor.")
    return {"original_images": len(inventory), "unique_pixel_contents": len(inventory) -
            sum(len(g)-1 for g in groups), "pilot": len(pilot), "evaluation": len(evaluation),
            "excluded": excluded.to_dict("records"), "evaluation_class_counts": counts,
            "duplicate_groups": groups, "pixel_overlap": overlaps,
            "id_overlap": len(set(pilot.image_id) & set(evaluation.image_id)),
            "dimensions": report["dimensions"]}


def inspect_dataset(root, config):
    directory = dataset.find_dataset_dir(root / config["dataset_path"])
    inventory, groups = dataset.build_inventory(directory, root)
    previous = pd.read_csv(root / "results/metrics/dataset_inventory.csv")
    if inventory.to_dict("records") != previous[inventory.columns].to_dict("records"):
        raise ValueError("Güncel dosya kimlikleri veya boyutları envanterle eşleşmiyor.")
    parts = [pd.read_csv(root / "data/samples" / f"{name}_samples.csv")
             for name in ("pilot", "evaluation", "excluded")]
    report = validate_partitions(inventory, *parts, groups)
    samples = parts[1].merge(inventory[["image_id", "width", "height"]],
                             validate="one_to_one").to_dict("records")
    for sample in samples:
        sample["file_sha256"] = digest((root / sample["relative_path"]).read_bytes())
    return samples, report


def build_plan(config, frozen, grid):
    """Aynı parametreleri kullanan roller tek bir gerçek ölçümü paylaşır."""
    lookup = grid.set_index("parameter_id")
    base = grid[grid.is_baseline].set_index("filter_name")
    conditions = {(c["noise_type"], c["noise_level"]): c["filters"] for c in frozen["conditions"]}
    expected = opt.condition_list(config)
    if set(conditions) != set(expected) or len(conditions) != len(frozen["conditions"]):
        raise ValueError("Eksik veya tekrarlı gürültü düzeyi.")
    plan = {}
    for key in expected:
        methods = conditions[key]
        if set(methods) != set(FILTER_NAMES):
            raise ValueError("Filtre listesi değişmiş.")
        choices = []
        for name in FILTER_NAMES:
            if set(methods[name]) != set(CRITERIA):
                raise ValueError("Eksik parametre seçimi.")
            roles = {"baseline": {"parameter_id": base.loc[name, "parameter_id"],
                                  "parameters": config["filters"][name]}, **methods[name]}
            shared = {}
            for role, value in roles.items():
                pid = value["parameter_id"]
                if (pid not in lookup.index or lookup.at[pid, "filter_name"] != name
                        or json.loads(lookup.at[pid, "filter_parameters"]) != value["parameters"]):
                    raise ValueError("Parametre kimliği ile gerçek ayar farklı.")
                shared.setdefault(pid, []).append(role)
            for pid, labels in shared.items():
                choices.append(Choice(pid, name, roles[labels[0]]["parameters"], tuple(labels)))
        plan[key] = choices
    return plan


def verify_pilot(root, config, search, pilot, frozen):
    """Yalnızca kayıtlı pilot tablolarını denetler. Yeni parametre seçmez."""
    folder = root / PILOT_DIR
    summary = read_json(folder / "optimization_summary.json")
    if (summary["status"] != "complete" or not summary["pilot_only"]
            or not summary["cross_validation_stage6"]["passed"]
            or read_json(folder.parent / "config/experiment_config_snapshot.json") != config
            or read_json(folder.parent / "config/optimization_config_snapshot.json") != search):
        raise ValueError("Aşama 7 durumu veya ayarları geçersiz.")
    grid = opt.parameter_grid(search, config["filters"])
    pd.testing.assert_frame_equal(grid, pd.read_csv(folder / "parameter_grid.csv"))
    raw = pd.read_csv(folder / "optimization_raw_results.csv", usecols=opt.KEY)
    if (len(raw) != 147000 or raw.duplicated(opt.KEY).any()
            or set(raw.image_id) != set(pilot.image_id)
            or set(raw.parameter_id) != set(grid.parameter_id)
            or set(raw.groupby(opt.LEVEL).groups) != set(opt.condition_list(config))
            or not raw.groupby(exp.CONDITION).size().eq(len(grid)).all()):
        raise ValueError("Pilot tarama tablosu eksik veya tekrarlı.")
    tables = []
    for role in CRITERIA:
        table = pd.read_csv(folder / f"best_{role}_parameters.csv")
        if len(table) != 30 or table.duplicated(opt.GROUP).any() or not table.criterion.eq(role).all():
            raise ValueError("Pilot seçimi eksik veya mükerrer.")
        tables.append(table)
    selected = pd.concat(tables, ignore_index=True)
    if frozen != parameter_export(selected, search):
        raise ValueError("Sabit parametreler pilot seçimleriyle eşleşmiyor.")
    plan = build_plan(config, frozen, grid)
    pairs = sum(map(len, plan.values()))
    ids = {p.parameter_id for values in plan.values() for p in values}
    if (pairs, len(ids)) != (64, 24):
        raise ValueError("Aşama 7 tekil parametre sayıları değişmiş.")
    return plan, {"grid_size": len(grid), "pilot_rows": len(raw), "selections": len(selected),
                  "condition_parameter_pairs": pairs, "distinct_parameters": len(ids)}


def preflight(root):
    hashes = input_hashes(root)
    config, search, pilot, _, _ = opt.preflight(root)
    frozen = read_json(root / "config/optimized_parameters_v1.json")
    plan, counts = verify_pilot(root, config, search, pilot, frozen)
    samples, partitions = inspect_dataset(root, config)
    output = root / config["results_path"] / "evaluation" / EVALUATION_ID
    for name in ("config", "metrics", "figures", "logs", "checkpoints/quality",
                 "checkpoints/inputs", "checkpoints/benchmark"):
        (output / name).mkdir(exist_ok=True, parents=True)
    settings = {"evaluation_id": EVALUATION_ID, "sha256": hashes, "partitions": partitions,
                "pilot_verification": counts, "repetition_index": 0, "random_seed": 42,
                "image_files_sha256": json_digest(samples), "ssim_constants": opt.SSIM_CONSTANTS,
                "versions": {"numpy": np.__version__, "opencv": cv2.__version__,
                             "skimage": skimage.__version__}}
    signature = json_digest(settings)
    path = output / "config/experiment_manifest.json"
    if path.exists():
        manifest = read_json(path)
        if manifest["signature"] != signature or manifest["inputs"] != settings:
            raise ValueError("Deney girdileri değişti. Önceki deney korunuyor.")
    else:
        for name, snapshot in SNAPSHOTS.items():
            data = (root / name).read_bytes()
            if digest(data) != hashes[name]:
                raise ValueError("Başlangıç ayarları değişti.")
            (output / "config" / snapshot).write_bytes(data)
        manifest = {"evaluation_id": EVALUATION_ID, "signature": signature, "sha256": hashes,
                    "inputs": settings, "created_at": datetime.now().astimezone().isoformat(),
                    "snapshots": SNAPSHOTS, "workers": WORKERS}
        exp.write_json(path, manifest)
    study = Study(root, output, config, plan, samples, manifest)
    verify_snapshots(study)
    print(f"Preflight OK | {counts} | Evaluation {len(samples)} | Workers {WORKERS}", flush=True)
    return study


def peak_memory_mb():
    """Bağımlılık eklemeden işletim sisteminin süreç bellek tepesini okur."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

        counters = Counters()
        size = ctypes.sizeof(counters)
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE
        read = ctypes.windll.psapi.GetProcessMemoryInfo
        read.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not read(current(), ctypes.byref(counters), size):
            raise ctypes.WinError()
        return counters.peak / 2**20
    import resource
    import sys
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def result_id(image_id, key, pid):
    return f"{image_id}_{key[0]}_{key[1]:g}_{pid}"


def load_original(root, sample):
    path = root / sample["relative_path"]
    if digest(path.read_bytes()) != sample["file_sha256"]:
        raise ValueError("Görüntünün dosya özeti değişti.")
    image = dataset.read_image(path)
    if image.shape != (sample["height"], sample["width"], 3) or image.dtype != np.uint8:
        raise ValueError("RGB görüntü boyutu veya türü değişmiş.")
    image.flags.writeable = False
    return image


def scan_image(root, sample, config, plan):
    """Bir görüntüde her gürültüyü bir kez üretir, seçilmiş her adayı bir kez puanlar."""
    original = load_original(root, sample)
    image_id = sample["image_id"]
    rows, arrays = [], []
    for key, choices in plan.items():
        noisy = generate_noisy_image(original, image_id, *key, config)
        noisy.flags.writeable = False
        sha = digest(noisy)
        seed = str(noise_seed(config["random_seed"], image_id, *key))
        scores = opt.calculate_quality_metrics(original, noisy, config["metrics"])
        candidates = [(p.parameter_id, p.filter_name, p.parameters) for p in choices]
        result = opt.score_candidates(original, noisy, candidates, config["metrics"], scores)
        reference = dict(parameter_id="noisy", filter_name="noisy", **scores,
                         **dict.fromkeys(exp.IMPROVEMENTS, 0.0))
        for item in [reference, *result]:
            rows.append(dict(unique_result_id=result_id(image_id, key, item["parameter_id"]),
                             noise_type=key[0], noise_level=key[1], seed=seed,
                             noisy_sha256=sha, **item))
        if digest(noisy) != sha:
            raise ValueError("Gürültülü girdi işlem sırasında değişti.")
        arrays.append(noisy)
    return rows, np.stack(arrays), os.getpid(), peak_memory_mb()


def checkpoint_path(study, phase, sample):
    ext = ".npy" if phase == "inputs" else ".json"
    return study.output / "checkpoints" / phase / (sample["image_id"] + ext)


def save_records(study, phase, sample, rows):
    payload = {"signature": study.signature, "image_id": sample["image_id"],
               "phase": phase, "rows": rows}
    exp.write_json(checkpoint_path(study, phase, sample),
                   {"payload": payload, "checksum": json_digest(payload)})


def load_records(study, phase, sample):
    """Yarım, bozuk veya farklı ayarlarla üretilmiş ara kayıtları reddeder."""
    path = checkpoint_path(study, phase, sample)
    if not path.exists():
        return None
    try:
        saved = read_json(path)
        data = saved["payload"]
        rows = data["rows"]
        if (saved["checksum"] != json_digest(data) or data["signature"] != study.signature
                or data["phase"] != phase or data["image_id"] != sample["image_id"]):
            return None
        expected = {}
        for key, choices in study.plan.items():
            items = [(p.parameter_id, p.filter_name) for p in choices]
            if phase == "quality":
                items.append(("noisy", "noisy"))
            for pid, name in items:
                expected[result_id(sample["image_id"], key, pid)] = (*key, pid, name)
        if len(rows) != len(expected):
            return None
        hashes = {}
        for row in rows:
            key = row["noise_type"], row["noise_level"]
            if expected.pop(row["unique_result_id"]) != (*key, row["parameter_id"], row["filter_name"]):
                return None
            if (row["seed"] != str(noise_seed(study.config["random_seed"], sample["image_id"], *key))
                    or len(row["noisy_sha256"]) != 64
                    or hashes.setdefault(key, row["noisy_sha256"]) != row["noisy_sha256"]):
                return None
            if phase == "benchmark":
                for field in ("session", "family_position", "within_filter_position", "order_position"):
                    if not isinstance(row[field], int) or row[field] < 1:
                        return None
        fields = opt.MEASURES if phase == "quality" else TIMING_FIELDS
        if not np.isfinite([[r[k] for k in fields] for r in rows]).all():
            return None
        return rows
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None


TIMING_FIELDS = [f"time_run_{i}_ms" for i in range(1, 6)] + [
    "time_median_ms", "time_mean_ms", "time_std_ms", "time_min_ms", "time_max_ms",
    "time_ms_per_megapixel"]


def progress(study, phase, count, resumed, start):
    elapsed = time.perf_counter() - start
    total = len(study.samples)
    left = elapsed * (total-count) / max(1, count-resumed)
    pairs = sum(map(len, study.plan.values()))
    scored = (len(study.plan) + pairs) * (count if phase == "quality" else total)
    timed = 0 if phase == "quality" else count*pairs*study.config["benchmark"]["timing_repetitions"]
    line = (f"{phase} | Images {count}/{total} | Conditions {count*len(study.plan)} | "
            f"Unique quality {scored} | Timings {timed} | {count/total:.2%} | "
            f"Elapsed {elapsed:.1f}s | ETA {left:.1f}s")
    if count % 20 == 0 or count == total or count == resumed+1:
        print(line, flush=True)
    with (study.output / "logs/progress.log").open("a", encoding="utf-8") as log:
        log.write(line + "\n")
    return elapsed


def run_quality(study):
    """İlk yirmi dosyayı ayrı zamanlar. Havuzda çalışan sayısı kadar iş bekletir."""
    start = time.perf_counter()
    path = study.output / "logs/quality.json"
    pending = [s for s in study.samples if load_records(study, "quality", s) is None]
    resumed = len(study.samples) - len(pending)
    try:
        previous = read_json(path)
    except (OSError, ValueError):
        previous = {}
    if not pending and previous.get("completed") == resumed:
        return previous
    info = {"resumed": resumed, "workers": WORKERS, "worker_peak_mib": {},
            "first_20": previous.get("first_20"), "completed": resumed}
    count = resumed
    print(f"Quality | Reused {resumed} valid image checkpoints", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=opt._worker_init) as pool:
        jobs = {}

        def submit(sample):
            future = pool.submit(scan_image, study.root, sample, study.config, study.plan)
            jobs[future] = sample

        for batch in (pending[:20], pending[20:]):
            queue = iter(batch)
            for _ in range(min(len(batch), WORKERS)):
                submit(next(queue))
            while jobs:
                future = next(as_completed(jobs))
                sample = jobs.pop(future)
                rows, inputs, pid, peak = future.result()
                # Ölçümlerde aynı dizileri kullanmak için geçici piksel önbelleği.
                cache = checkpoint_path(study, "inputs", sample)
                temp = cache.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.save(stream, inputs, allow_pickle=False)
                temp.replace(cache)
                save_records(study, "quality", sample, rows)
                info["worker_peak_mib"][str(pid)] = peak
                count += 1
                elapsed = progress(study, "quality", count, resumed, start)
                if count-resumed == 20 and not info["first_20"]:
                    estimate = elapsed * len(study.samples) / 20
                    info["first_20"] = {"seconds": elapsed, "estimated_quality_seconds": estimate}
                    print(f"20 images: {elapsed:.3f}s | Estimated quality: {estimate:.3f}s", flush=True)
                info.update(completed=count, elapsed_seconds=elapsed, parent_peak_mib=peak_memory_mb())
                if count % 20 == 0:
                    exp.write_json(path, info)
                following = next(queue, None)
                if following is not None:
                    submit(following)
    info["seconds"] = time.perf_counter() - start
    exp.write_json(path, info)
    return info


def completed_result(study):
    """Doğrulanmış deney tekrar açılırsa özgün süre raporunu korur."""
    metrics = study.output / "metrics"
    try:
        result = read_json(metrics / "evaluation_summary.json")
        if result["status"] != "complete" or result["signature"] != study.signature:
            return None
        report = read_json(metrics / "data_integrity_report.json")
        files = report["file_sha256"]
        if (not report["passed"] or report["counts"] != result["counts"]
                or len(files) != 23 or not (metrics / "benchmark_environment.json").is_file()):
            return None
        for name, expected in files.items():
            path = study.output / name
            if path.parent not in (metrics, study.output / "figures"):
                return None
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    return None
        return result
    except (OSError, TypeError, ValueError, KeyError):
        return None
