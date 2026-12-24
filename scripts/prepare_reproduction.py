"""Yayımlanmış sonuçlara dokunmadan deneyler için boş bir çalışma kopyası açar."""

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def prepare(destination: Path) -> None:
    destination = destination.expanduser().resolve()
    # Var olan bir çalışmanın sonuçlarını yanlışlıkla ezmemek için yeni dizin gerekir.
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError("Choose a new folder outside the application directory.")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("src", "config", "data/raw", "data/samples", "results"):
        (destination / name).mkdir(parents=True)
    for pattern in ("src/*.py", "run_*.py", "requirements.txt", "config/experiment_config.json",
                    "config/optimization_config.json"):
        for source in ROOT.glob(pattern):
            shutil.copy2(source, destination / source.relative_to(ROOT))
    print("Experiment workspace created:", destination)
    print("Copy UCMerced_LandUse/Images into data/raw before starting the dataset analysis.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a new results-free experiment workspace.")
    parser.add_argument("destination", type=Path)
    try:
        prepare(parser.parse_args().destination)
    except (OSError, ValueError) as error:
        parser.error(str(error))
