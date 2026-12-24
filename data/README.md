# UC Merced aerial images

## Sample library

The release contains a [file and checksum list](demo_files.sha256). Setup obtains 42 original TIFFs locally, two per class. The archive is not bundled. Check the [attribution and usage notes](../THIRD_PARTY_NOTICES.md) before downloading.

- Run `Setup.bat` on Windows for automatic acquisition. The helper first checks `UCMERCED_ZIP`, then `data/raw/UCMerced_LandUse.zip`. Otherwise it downloads the pinned archive to a temporary directory.
- To avoid downloading the archive, supply your existing ZIP before setup. In Command Prompt, use `set "UCMERCED_ZIP=..\UCMerced_LandUse.zip"` if the archive is next to the application folder. Alternatively run `python scripts/prepare_samples.py --archive "..\UCMerced_LandUse.zip"` with your configured Python environment.
- With packages already installed, a complete local Images directory also works directly via `python main.py --dataset "..\UCMerced_LandUse\Images"`. No archive is needed in that case.
- The helper validates the archive SHA-256 and each sample before writing it. It rejects changed local files. A second successful run uses only local files. The full study still requires the complete tree below.

The separate `samples/` directory contains the pilot, evaluation and exclusion lists for the full study. It contains no image files.

```text
data/
  sample/Images/airplane/airplane19.tif
  sample/Images/airplane/airplane62.tif
  sample/Images/...                   (20 more class folders)
  samples/pilot_samples.csv
  samples/evaluation_samples.csv
  samples/excluded_samples.csv
  raw/UCMerced_LandUse/Images/        (optional full library)
    agricultural/agricultural00.tif
    airplane/airplane00.tif
    ...
```

Dataset Explorer reports the files available for browsing. A sample image's partition label refers to the original study. Dashboard and Analytics use the archived full-study tables in both modes.

## Full library

The [UC Merced Computer Vision Lab](https://vision.ucmerced.edu/datasets/) provides the dataset description. The aerial images come from the USGS National Map Urban Area Imagery collection. The study obtained the archive from the [TorchGeo mirror](https://huggingface.co/datasets/torchgeo/ucmerced). See the [acquisition record](../docs/DATASET_ANALYSIS.md) for the original download and integrity checks.

1. Reuse an existing full copy or manually download [the recorded ZIP revision](https://huggingface.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip). Its recorded SHA-256 is `06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb`.
2. Verify the archive and extract it into an empty folder. Preserve the `Images/<class>/<filename>.tif` structure and all 2,100 names. Leave the sample and split folders in place.
3. Place the full tree under `data/raw/UCMerced_LandUse/Images` and restart the application. For browsing, `data/raw/Images` also works.

To keep the files elsewhere, pass the existing directory from the application root. This example assumes a sibling dataset directory.

```bat
python main.py --dataset "..\UCMerced_LandUse\Images"
```

Alternatively, set `UCMERCED_IMAGES` to the full Images directory before launch. The command-line option takes precedence. An explicitly selected incomplete library produces an error. Without an explicit path, the application uses a complete local library if available and otherwise opens the sample.

The experiment scripts use the [standard directory layout in their own workspace](../docs/REPRODUCIBILITY.md). The GUI option only affects browsing and interactive work.

## Dataset citation

Yi Yang and Shawn Newsam. *Bag-Of-Visual-Words and Spatial Extensions for Land-Use Classification*. ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems, 2010.
