"""Kalite havuzu kapandıktan sonra sabit ayarların seri OpenCV sürelerini ölçer."""

import time
from datetime import datetime

import numpy as np

from . import evaluation as ev, experiments as exp
from .filters import FILTER_NAMES, prepare_filter
from .noise import generate_noisy_image, noise_seed
from .optimization_report import measurement_order


def checked_inputs(study, sample):
    """Önbellekteki on girdiyi kalite kaydına karşı doğrular. Bozuksa aynı tohumu kullanır."""
    rows = ev.load_records(study, "quality", sample)
    if not rows:
        raise ValueError(f"Eksik kalite kaydı: {sample['image_id']}")
    expected = [r["noisy_sha256"] for r in rows if r["filter_name"] == "noisy"]
    shape = (len(study.plan), sample["height"], sample["width"], 3)

    def matches(arrays):
        return (arrays.shape == shape and arrays.dtype == np.uint8
                and [ev.digest(array) for array in arrays] == expected)

    path = ev.checkpoint_path(study, "inputs", sample)
    try:
        with path.open("rb") as source:
            arrays = np.load(source, allow_pickle=False)
        valid = matches(arrays)
    except (OSError, EOFError, ValueError):
        valid = False
    if not valid:
        original = ev.load_original(study.root, sample)
        arrays = np.stack([generate_noisy_image(original, sample["image_id"], *key, study.config)
                           for key in study.plan])
        if not matches(arrays):
            raise ValueError("Süre ölçümü ve kalite taraması aynı girdiyi kullanmıyor.")
    arrays.flags.writeable = False
    return arrays, expected, not valid


def warm_up(plan, image, runs):
    """Tüm düzeylerdeki aynı konfigürasyonu oturum başına yalnızca bir kez ısıtır."""
    calls = {}
    for choices in plan.values():
        for choice in choices:
            if choice.parameter_id not in calls:
                call = prepare_filter(image, choice.filter_name, choice.parameters)
                calls[choice.parameter_id] = exp._warm_up(call, runs)
    return calls


def benchmark_image(study, sample, index, arrays, hashes, session):
    """Sıralamayı özgün görüntü indeksine bağlar. Devam edildiğinde sıra korunur."""
    image_id = sample["image_id"]
    repetitions = study.config["benchmark"]["timing_repetitions"]
    rows = []
    for j, (key, choices) in enumerate(study.plan.items()):
        by_filter = {name: sorted((p for p in choices if p.filter_name == name),
                                  key=lambda p: p.parameter_id) for name in FILTER_NAMES}
        order = measurement_order(by_filter, index, j)
        array = arrays[j]
        seed = str(noise_seed(study.config["random_seed"], image_id, *key))
        for pos, (family, within, p) in enumerate(order, 1):
            call = prepare_filter(array, p.filter_name, p.parameters)
            _, times = exp._measure_filter(call, array.shape, repetitions)
            rows.append({"unique_result_id": ev.result_id(image_id, key, p.parameter_id),
                         "filter_name": p.filter_name, "parameter_id": p.parameter_id,
                         "noise_type": key[0], "noise_level": key[1], "seed": seed,
                         "noisy_sha256": hashes[j], "session": session,
                         "order_position": pos, "family_position": family,
                         "within_filter_position": within, **times})
        if ev.digest(array) != hashes[j]:
            raise ValueError("Zaman ölçümü sırasında piksel içeriği değişti.")
    return rows


def run_benchmark(study):
    """Ayrı ara kayıtlardan devam eder. Yeniden başlatma ısınmalarını ayrı bildirir."""
    from run_metrics_validation import save_environment

    settings = study.config["benchmark"]
    log = study.output / "logs/benchmark.json"
    info = ev.read_json(log) if log.exists() else {"sessions": [], "signature": study.signature}
    if info["signature"] != study.signature:
        raise ValueError("Ölçüm oturumu farklı bir deneyden geliyor.")
    pending = [(i, s) for i, s in enumerate(study.samples)
               if ev.load_records(study, "benchmark", s) is None]
    reused = len(study.samples) - len(pending)
    print(f"Serial benchmark | Reused {reused} image checkpoints | Pool closed", flush=True)
    if not pending:
        if not info["sessions"]:
            raise ValueError("Zaman kayıtlarının oturum bilgisi eksik.")
        return info
    with exp.benchmark_settings(settings):
        metrics = study.output / "metrics"
        save_environment(metrics, settings)
        environment = ev.read_json(metrics / "benchmark_environment.json")
        environment.update(search_pool_closed=True, benchmark_workers=1,
                           quality_workers=ev.WORKERS, opencv_threads_per_worker=1)
        exp.write_json(metrics / "benchmark_environment.json", environment)
        session = {"id": len(info["sessions"])+1, "started_at": datetime.now().astimezone().isoformat(),
                   "environment": environment, "warmups_by_parameter": {},
                   "resumed_images": reused, "replayed_inputs": 0}
        info["sessions"].append(session)
        start = time.perf_counter()
        for completed, (index, sample) in enumerate(pending, 1):
            arrays, hashes, replayed = checked_inputs(study, sample)
            session["replayed_inputs"] += int(replayed)*len(arrays)
            if completed == 1:
                session["warmups_by_parameter"] = warm_up(study.plan, arrays[0], settings["warmup_runs"])
                session["warmup_calls"] = sum(session["warmups_by_parameter"].values())
                exp.write_json(log, info)
                print(f"Session {session['id']} | Warm-ups {session['warmup_calls']}", flush=True)
            rows = benchmark_image(study, sample, index, arrays, hashes, session["id"])
            ev.save_records(study, "benchmark", sample, rows)
            elapsed = ev.progress(study, "benchmark", reused+completed, reused, start)
            session.update(images=completed, seconds=elapsed)
            if completed % 20 == 0:
                exp.write_json(log, info)
    session["finished_at"] = datetime.now().astimezone().isoformat()
    session["seconds"] = time.perf_counter() - start
    info["initial_warmups"] = info["sessions"][0]["warmup_calls"]
    info["additional_warmups"] = sum(s["warmup_calls"] for s in info["sessions"][1:])
    exp.write_json(log, info)
    return info
