"""Küçük ve geçici matrislerle okuma, envanter ve örneklemeyi sınar."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.dataset import (
    build_inventory, find_dataset_dir, list_images, pixel_digest,
    read_image, select_samples, validate_dataset,
)


def test_read_image_preserves_rgb_and_dimensions(tmp_path):
    # OpenCV'nin yazdığı BGR sırası ile döndürülen RGB sırası farklı olmalıdır.
    bgr = np.array([[[0, 10, 255], [230, 2, 1]]], dtype=np.uint8)
    path = tmp_path / "örnek.tif"
    cv2.imencode(".tif", bgr)[1].tofile(path)
    image = read_image(path)
    np.testing.assert_array_equal(image, [[[255, 10, 0], [1, 2, 230]]])
    assert image.dtype == np.uint8


def test_discovery_inventory_duplicates_and_corrupt_files(tmp_path):
    folder = tmp_path / "raw" / "UCMerced_LandUse" / "Images"
    forest = folder / "forest"
    beach = folder / "beach"
    forest.mkdir(parents=True)
    beach.mkdir()
    pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    cv2.imencode(".tif", pixels)[1].tofile(forest / "a.TIF")
    cv2.imencode(".png", pixels)[1].tofile(beach / "b.png")
    (beach / "empty.tif").touch()
    (beach / "broken.tif").write_bytes(b"not a TIFF")
    (forest / "readme.txt").touch()

    assert find_dataset_dir(tmp_path / "raw") == folder
    paths = list_images(folder)
    assert len(paths) == 4 and paths[0] == beach / "b.png"
    with pytest.raises(ValueError):
        read_image(beach / "broken.tif")
    inventory, groups = build_inventory(folder, tmp_path)
    report = validate_dataset(inventory)
    assert report["class_counts"] == {"beach": 3, "forest": 1}
    assert report["dimensions"] == {"4x3": 2}
    assert len(report["unexpected_dimensions"]) == 2
    assert report["readable_images"] == 2 and len(report["unreadable_files"]) == 2
    assert len(groups) == 1 and len(groups[0]) == 2
    assert inventory.is_duplicate.tolist() == inventory.is_readable.tolist()
    assert inventory.image_id.is_unique
    assert inventory.relative_path.iloc[0] == "raw/UCMerced_LandUse/Images/beach/b.png"
    assert all((tmp_path / name).is_file() for name in inventory.relative_path)
    assert build_inventory(folder, tmp_path)[0].image_id.equals(inventory.image_id)
    assert pixel_digest(pixels) != pixel_digest(pixels.reshape(4, 3, 3))


def test_empty_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="görüntü yok"):
        find_dataset_dir(tmp_path)
    with pytest.raises(FileNotFoundError):
        find_dataset_dir(tmp_path / "missing")


def test_pilot_is_balanced_reproducible_and_distinct():
    rows = [
        {"class_name": name, "image_id": f"{name}_{j}", "filename": f"{j}.tif",
         "relative_path": (Path(name) / f"{j}.tif").as_posix(),
         "is_readable": j != 0, "is_duplicate": j == 1}
        for name in ("forest", "beach") for j in range(10)
    ]
    frame = pd.DataFrame(rows)
    pilot = select_samples(frame, per_class=5, seed=42)
    repeated = select_samples(frame.iloc[::-1], per_class=5, seed=42)
    pd.testing.assert_frame_equal(pilot, repeated)
    assert pilot.groupby("class_name").size().to_dict() == {"beach": 5, "forest": 5}
    assert pilot.image_id.is_unique and pilot.relative_path.is_unique
    assert not pilot.filename.isin(["0.tif", "1.tif"]).any()
    with pytest.raises(ValueError, match="uygun görüntü yok"):
        select_samples(frame, per_class=9, seed=42)
