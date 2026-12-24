"""Dağıtımda beklenen özetleri, tam çalışmada ayrıca ham tabloları denetler."""
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "compact_results.sha256"


def verify_compact_files(folder):
    if not MANIFEST.is_file():
        return
    count = 0
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ")
        path = ROOT / relative
        if not path.is_relative_to(folder):
            continue
        count += 1
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, relative
    assert count > 0, f"No checksums for {folder.name}"


def require_full_tables(metrics, names):
    missing = [name for name in names if not (metrics / name).is_file()]
    if MANIFEST.is_file() and len(missing) == len(names):
        verify_compact_files(metrics.parent)
        pytest.skip("Compact release. Full study tables required for this integration test.")
    assert not missing, f"Incomplete study archive. Missing {missing}"
