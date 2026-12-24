"""Kurulum sırasında yalnızca doğrulanmış 42 örneği yerel olarak hazırlar."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import urllib.request
import zipfile

DATA = Path(__file__).resolve().parents[1] / "data"
URL = ("https://huggingface.co/datasets/torchgeo/ucmerced/resolve/"
       "7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip")
ARCHIVE_HASH = "06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(archive=None):
    entries = {}
    for line in (DATA / "demo_files.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ")
        if (len(Path(name).parts) != 2 or Path(name).anchor or ".." in Path(name).parts
                or not name.endswith(".tif")):
            raise ValueError("Invalid sample path.")
        entries[name] = expected
    if len(entries) != 42:
        raise ValueError("Invalid demo manifest.")
    root = DATA / "sample/Images"
    missing = []
    for name, expected in entries.items():
        target = root / name
        if not target.exists():
            missing.append(name)
        elif digest(target) != expected:
            raise ValueError(f"Unexpected local file {name}. Use a fresh directory.")
    if not missing:
        print("42 demo TIFFs verified.")
        return

    with TemporaryDirectory() as folder:
        if archive is None:
            archive = DATA / "raw/UCMerced_LandUse.zip"
            if not archive.exists():
                archive = Path(folder) / "ucmerced.zip"
                print("Downloading the UC Merced archive (317 MiB) from TorchGeo...")
                with urllib.request.urlopen(URL, timeout=120) as response, archive.open("xb") as target:
                    while block := response.read(1024 * 1024):
                        target.write(block)
        if digest(archive) != ARCHIVE_HASH:
            raise ValueError("UC Merced archive checksum mismatch.")
        with zipfile.ZipFile(archive) as source:
            for name in missing:
                content = source.read("UCMerced_LandUse/Images/" + name)
                if hashlib.sha256(content).hexdigest() != entries[name]:
                    raise ValueError(f"Sample checksum mismatch for {name}.")
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(content)
    print("42 demo TIFFs verified and ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the local UC Merced sample library.")
    parser.add_argument("--archive", type=Path, default=os.getenv("UCMERCED_ZIP"))
    try:
        prepare(parser.parse_args().archive)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Sample setup failed. See data/README.md. {error}") from error
