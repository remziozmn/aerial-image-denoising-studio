"""UC Merced dosyalarını bulur, özgün pikselleri inceler ve örneklem seçer."""

import hashlib
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


FORMATS = {
    ".tif": "TIFF", ".tiff": "TIFF", ".png": "PNG",
    ".jpg": "JPEG", ".jpeg": "JPEG", ".bmp": "BMP",
}
SAMPLE_COLUMNS = ["image_id", "class_name", "filename", "relative_path"]


def list_images(directory: Path) -> list[Path]:
    """Alt klasörleri tarar, dosya sistemi sırasından bağımsız bir liste döndürür."""
    return sorted(
        (p for p in directory.rglob("*") if p.suffix.lower() in FORMATS and p.is_file()),
        key=lambda p: p.as_posix(),
    )


def find_dataset_dir(raw_dir: Path) -> Path:
    """Arşivdeki Images klasörünü veya doğrudan sınıfları içeren dizini bulur."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Veri klasörü bulunamadı: {raw_dir}")
    candidates = [
        p for p in raw_dir.rglob("Images") if p.is_dir() and list_images(p)
    ]
    if len(candidates) > 1:
        raise ValueError("Birden fazla Images klasörü bulundu. dataset_path değerini daraltın.")
    if candidates:
        return candidates[0]
    if list_images(raw_dir):
        return raw_dir
    raise FileNotFoundError(f"{raw_dir} içinde görüntü yok. UC Merced arşivini çıkartın.")


def read_image(path: Path) -> np.ndarray:
    """Özgün boyutu ve veri tipini korur. Renkli görüntüleri RGB veya RGBA döndürür."""
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    except (OSError, cv2.error) as exc:
        raise ValueError(f"Görüntü okunamadı: {path}") from exc
    if image is None:
        raise ValueError(f"Görüntü çözümlenemedi: {path}")
    if image.ndim == 2:
        return image
    code = cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGB
    return cv2.cvtColor(image, code)


def pixel_digest(image: np.ndarray) -> str:
    """Dosya kodlamasından bağımsız olarak piksel içeriğini karşılaştırır."""
    digest = hashlib.sha256(f"{image.shape}|{image.dtype}".encode())
    digest.update(np.ascontiguousarray(image))
    return digest.hexdigest()


def build_inventory(directory: Path, root: Path) -> tuple[pd.DataFrame, list[list[str]]]:
    """Tek seferde bir görüntü okuyarak envanteri ve aynı içerikli grupları çıkarır."""
    paths = list_images(directory)
    if not paths:
        raise FileNotFoundError(f"Görüntü bulunamadı: {directory}")
    rows = []
    groups = {}
    for index, path in enumerate(paths, 1):
        if index == 1 or index % 250 == 0 or index == len(paths):
            print(f"Inspecting image {index}/{len(paths)}", flush=True)
        key = path.relative_to(directory)
        relative_path = path.relative_to(root).as_posix()
        row = {
            "image_id": "ucm_" + hashlib.sha256(key.as_posix().encode()).hexdigest()[:20],
            "filename": path.name,
            "relative_path": relative_path,
            "class_name": key.parts[0] if len(key.parts) > 1 else "unclassified",
            "width": None, "height": None, "channels": None, "dtype": None,
            "file_format": FORMATS[path.suffix.lower()],
            "file_size_bytes": path.stat().st_size,
            "is_readable": False,
        }
        try:
            image = read_image(path)
        except ValueError:
            rows.append(row)
            continue
        row.update(
            width=image.shape[1], height=image.shape[0],
            channels=1 if image.ndim == 2 else image.shape[2],
            dtype=str(image.dtype), is_readable=True,
        )
        groups.setdefault(pixel_digest(image), []).append(relative_path)
        rows.append(row)

    duplicates = [paths for paths in groups.values() if len(paths) > 1]
    inventory = pd.DataFrame(rows)
    for field in ("width", "height", "channels"):
        inventory[field] = inventory[field].astype("Int64")
    if not inventory.image_id.is_unique:
        raise ValueError("Görüntü kimlikleri benzersiz değil.")
    inventory["is_duplicate"] = inventory.relative_path.isin(
        [path for group in duplicates for path in group]
    )
    return inventory, duplicates


def validate_dataset(inventory: pd.DataFrame) -> dict:
    """Beklenen değerlerden sapmaları raporlar, özgün dosyalara dokunmaz."""
    counts = inventory.class_name.value_counts().sort_index().to_dict()
    valid = inventory[inventory.is_readable]
    unusual = valid[(valid.width != 256) | (valid.height != 256)]
    dimensions = valid.groupby(["width", "height"]).size()
    return {
        "total_images": len(inventory),
        "readable_images": len(valid),
        "unreadable_files": inventory.loc[~inventory.is_readable, "relative_path"].tolist(),
        "duplicate_members": int(inventory.is_duplicate.sum()),
        "total_classes": len(counts),
        "class_counts": counts,
        "matches_expected_counts": len(counts) == 21 and all(n == 100 for n in counts.values()),
        "file_size_bytes": int(inventory.file_size_bytes.sum()),
        "formats": inventory.file_format.value_counts().to_dict(),
        "dtypes": valid.dtype.value_counts().to_dict(),
        "channels": {str(k): int(v) for k, v in valid.channels.value_counts().items()},
        "dimensions": {f"{w}x{h}": int(n) for (w, h), n in dimensions.items()},
        "unexpected_dimensions": unusual[["relative_path", "width", "height"]].to_dict("records"),
    }


def select_samples(inventory: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Her sınıfta sıralanmış, okunabilir ve tekrarsız dosyalardan geri koymadan seçer."""
    rng = random.Random(seed)
    selected = []
    for name, group in inventory.groupby("class_name", sort=True):
        eligible = group[group.is_readable & ~group.is_duplicate].sort_values("relative_path")
        if len(eligible) < per_class:
            raise ValueError(f"{name} sınıfında {per_class} uygun görüntü yok.")
        indices = rng.sample(range(len(eligible)), per_class)
        selected.append(eligible.iloc[indices][SAMPLE_COLUMNS])
    return pd.concat(selected, ignore_index=True)


def experiment_splits(inventory: pd.DataFrame, pilot: pd.DataFrame, duplicates: list):
    """Piksel eşleşmelerinde sıralı ilk dosyayı korur, kalan kopyaları ayırır."""
    if not inventory.image_id.is_unique or not inventory.relative_path.is_unique:
        raise ValueError("Envanter kimlikleri ve yolları benzersiz olmalıdır.")
    by_path = inventory.set_index("relative_path")
    originals = {}
    for group in duplicates:
        first, *copies = sorted(group)
        for path in copies:
            originals[path] = by_path.at[first, "image_id"]

    unavailable = inventory.relative_path.isin(originals) | ~inventory.is_readable
    excluded = inventory.loc[unavailable, SAMPLE_COLUMNS].copy()
    excluded["exclusion_reason"] = np.where(
        excluded.relative_path.isin(originals), "duplicate_pixels", "unreadable"
    )
    excluded["original_image_id"] = [originals.get(path, "") for path in excluded.relative_path]

    pilot = pilot[SAMPLE_COLUMNS].reset_index(drop=True).copy()
    if not pilot.image_id.is_unique:
        raise ValueError("Pilot listesinde aynı kimlik birden fazla kez geçiyor.")
    # Gerekirse yalnızca dışlanan pilot satırını aynı sınıftaki ilk uygun dosyayla değiştir.
    for index in pilot.index[pilot.image_id.isin(excluded.image_id)]:
        candidates = inventory[
            inventory.class_name.eq(pilot.at[index, "class_name"])
            & inventory.is_readable & ~inventory.is_duplicate
            & ~inventory.image_id.isin(pilot.image_id)
        ].sort_values("relative_path")
        if candidates.empty:
            raise ValueError("Pilot için aynı sınıfta benzersiz yedek görüntü yok.")
        pilot.loc[index] = candidates.iloc[0][SAMPLE_COLUMNS]

    evaluation = inventory.loc[
        ~unavailable & ~inventory.image_id.isin(pilot.image_id), SAMPLE_COLUMNS
    ].sort_values("relative_path")
    joined = pd.concat([pilot, evaluation, excluded[SAMPLE_COLUMNS]], ignore_index=True)
    if (not joined.image_id.is_unique or
            set(joined.itertuples(index=False, name=None)) !=
            set(inventory[SAMPLE_COLUMNS].itertuples(index=False, name=None))):
        raise ValueError("Listeler envanterle birebir eşleşmiyor.")
    if not pilot.class_name.value_counts().reindex(inventory.class_name.unique()).eq(5).all():
        raise ValueError("Her sınıfta beş pilot görüntü olmalıdır.")
    # Tüm eş piksel grupları gerçek görüntüler çözülerek elde edilmiştir.
    active = set(pilot.relative_path) | set(evaluation.relative_path)
    if any(len(active.intersection(group)) > 1 for group in duplicates):
        raise ValueError("Deney listelerinde aynı piksel içeriği tekrarlanıyor.")
    return pilot, evaluation.reset_index(drop=True), excluded.reset_index(drop=True)


def save_partitions(samples: Path, evaluation: pd.DataFrame, excluded: pd.DataFrame):
    evaluation.to_csv(samples / "evaluation_samples.csv", index=False)
    excluded.to_csv(samples / "excluded_samples.csv", index=False)


def verified_pilot(root: Path, config: dict) -> tuple[pd.DataFrame, dict]:
    """Gürültü üretmeden önce disk, envanter ve üç deney listesini karşılaştırır."""
    samples = root / "data/samples"
    saved = pd.read_csv(root / config["results_path"] / "metrics/dataset_inventory.csv")
    original = pd.read_csv(samples / "pilot_samples.csv")
    directory = find_dataset_dir(root / config["dataset_path"])
    inventory, groups = build_inventory(directory, root)
    current = inventory.sort_values("image_id")
    recorded = saved[inventory.columns].sort_values("image_id")
    if current.to_dict("records") != recorded.to_dict("records"):
        raise ValueError("Güncel görüntüler envanterle uyuşmuyor. Aşama 2'yi kontrol edin.")
    report = validate_dataset(inventory)
    if not report["matches_expected_counts"] or report["unreadable_files"]:
        raise ValueError("UC Merced dosya sayıları veya okunabilirlik denetimi başarısız.")
    if len(groups) != 1 or [Path(p).name for p in sorted(groups[0])] != [
        "airplane01.tif", "airplane02.tif"
    ]:
        raise ValueError("Beklenen uçak görüntüsü çifti piksel düzeyinde doğrulanamadı.")

    pilot, evaluation, excluded = experiment_splits(inventory, original, groups)
    if not pilot.equals(original):
        pilot.to_csv(samples / "pilot_samples.csv", index=False)
        save_partitions(samples, evaluation, excluded)
    for name, expected in [("evaluation", evaluation), ("excluded", excluded)]:
        path = samples / f"{name}_samples.csv"
        if not path.exists():
            expected.to_csv(path, index=False)
        actual = pd.read_csv(path)
        if not actual.sort_values("image_id", ignore_index=True).equals(
            expected.sort_values("image_id", ignore_index=True)
        ):
            raise ValueError(f"{name} listesi doğrulanamadı. Veri analizini yeniden çalıştırın.")
    return pilot, {
        "total": len(inventory), "classes": report["total_classes"],
        "nonstandard_dimensions": len(report["unexpected_dimensions"]),
        "pilot": len(pilot), "evaluation": len(evaluation), "excluded": len(excluded),
        "excluded_records": excluded.to_dict("records"),
        "id_overlap": len(set(pilot.image_id) & set(evaluation.image_id)),
        "pixel_overlap": sum(bool(set(pilot.relative_path).intersection(group))
                             and bool(set(evaluation.relative_path).intersection(group))
                             for group in groups),
    }
