"""Gri seviye, renk, kenar, histogram ve sınıf hesaplarını sınar."""

import cv2
import numpy as np
import pandas as pd
import pytest

from src.analysis import analyze_images, class_statistics, image_statistics, overall_statistics


def test_intensity_entropy_and_edges():
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    rgb[:, 5:] = 200
    original = rgb.copy()
    stats = image_statistics(rgb)
    assert stats["min_intensity"] == 0 and stats["max_intensity"] == 200
    assert stats["mean_intensity"] == stats["median_intensity"] == 100
    assert stats["std_intensity"] == 100
    assert stats["shannon_entropy"] == pytest.approx(1)
    assert 0 <= stats["edge_density"] <= 1
    assert stats["edge_density"] == pytest.approx(8 / 80)
    np.testing.assert_array_equal(rgb, original)


def test_rgb_statistics_and_gray_conversion():
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    stats = image_statistics(rgb)
    assert stats["min_intensity"] == 29
    assert stats["max_intensity"] == 76
    assert stats["mean_intensity"] == 52.5
    assert stats["red_mean"] == stats["blue_std"] == 127.5
    assert stats["green_mean"] == stats["green_std"] == 0
    assert image_statistics(rgb[:, :1])["shannon_entropy"] == 0


def test_aggregates_include_all_pixels_and_exclude_unreadable(tmp_path):
    rows = []
    for i, (width, value) in enumerate([(3, 20), (9, 80), (None, None)]):
        name = f"{i}.png"
        if width:
            pixels = np.full((2, width, 3), value, dtype=np.uint8)
            cv2.imencode(".png", pixels)[1].tofile(tmp_path / name)
        rows.append({
            "image_id": str(i), "class_name": "forest", "relative_path": name,
            "width": width, "height": 2 if width else None, "channels": 3,
            "is_readable": width is not None,
        })
    inventory = pd.DataFrame(rows)
    stats, counts = analyze_images(inventory, tmp_path)
    assert counts.shape == (3, 256)
    assert (counts[:, 20] == 6).all() and (counts[:, 80] == 18).all()
    assert (counts.sum(axis=1) == 24).all()
    group = class_statistics(inventory, stats).iloc[0]
    assert group.total_images == 3 and group.readable_images == 2
    assert group.mean_intensity == 50 and group.std_mean_intensity == 30
    assert group.min_width == 3 and group.max_width == 9
    assert group.mean_contrast == group.mean_entropy == group.mean_edge_density == 0
    overall = overall_statistics(stats, counts)
    assert overall["pixel_weighted_rgb_means"]["red"] == 65
    assert overall["image_statistics"]["mean_intensity"]["mean"] == 50
