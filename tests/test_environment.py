"""Aşama 1 ortamını, yapılandırmayı ve veri seti olmadan başlatmayı sınar."""

import json
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("config") / "experiment_config.json"
PACKAGES = {
    "numpy": "numpy",
    "opencv-python": "cv2",
    "scikit-image": "skimage",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "pillow": "PIL",
    "scipy": "scipy",
    "pytest": "pytest",
    "PySide6": "PySide6",
}
FOLDERS = (
    "data", "data/raw", "data/samples", "src", "config", "results",
    "results/metrics", "results/figures", "results/comparisons",
    "app", "tests", "docs",
)


@pytest.mark.parametrize("module_name", PACKAGES.values())
def test_package_import(module_name):
    import_module(module_name)


def test_direct_dependency_versions():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    expected = [f"{name}=={version(name)}" for name in PACKAGES]
    assert sorted(lines) == sorted(expected)


def test_required_folders():
    missing = [folder for folder in FOLDERS if not (ROOT / folder).is_dir()]
    assert not missing


def test_experiment_config():
    config = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    # Sonraki aşamaların ayarları kendi test modüllerinde sınanır.
    config.pop("noise")
    config.pop("filters")
    config.pop("metrics")
    config.pop("benchmark")
    assert config == {
        "random_seed": 42,
        "dataset_path": "data/raw",
        "results_path": "results",
        "image_mode": "RGB",
    }


def test_launcher_help(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--help"],
        cwd=tmp_path, capture_output=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert "--dataset" in result.stdout


def test_dependency_consistency():
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "pip", "check"],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr
