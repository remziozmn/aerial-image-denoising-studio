# UC Merced Land Use Dataset analysis

Stage 2 measured 2,100 readable TIFF images in 21 classes. The files contain 2,099 distinct pixel arrays. The analysis retains every original file and records the exceptions below.

## Dataset source

The [UC Merced Computer Vision Lab](https://vision.ucmerced.edu/datasets/) lists the dataset. Its linked archive server reset the connection during acquisition. The download used the [TorchGeo research dataset mirror](https://huggingface.co/datasets/torchgeo/ucmerced/tree/main) at the revision specified by the [TorchGeo loader](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/ucmerced.py).

| Item | Recorded value |
| --- | --- |
| Download date | 2026-12-19, Europe/Istanbul |
| Download URL | [UCMerced_LandUse.zip](https://huggingface.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip) |
| Archive size | 332,468,434 bytes |
| Verified SHA-256 | `06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb` |
| Extracted files | 439,089,572 bytes including two readme files |
| Image files alone | 439,087,240 bytes (418.75 MiB) |

For a new checkout, first check whether the extracted files already exist. If needed, save the linked ZIP under `data/raw/`. Verify its SHA-256 against the value above and check all member CRCs before extraction. These commands run from the project root in PowerShell.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\data\raw\UCMerced_LandUse.zip
.\.venv\Scripts\python.exe -m zipfile -t .\data\raw\UCMerced_LandUse.zip
```

Only extract a matching archive into an empty destination. Keep its original directory structure and avoid overwriting existing files.

## Dataset description

This is a collection of aerial photographs for land-use research. The archive's `readme.txt` identifies the source as the USGS National Map Urban Area Imagery collection. The measurements below describe the local files. They do not evaluate a denoising method.

## Dataset structure

```text
data/
├── raw/
│   ├── UCMerced_LandUse.zip
│   └── UCMerced_LandUse/
│       ├── Images/<class>/<filename>.tif
│       ├── readme.txt
│       └── readme.txt.bak
└── samples/
    └── pilot_samples.csv
```

The class is the first directory under `Images`. The inventory and pilot manifest store paths relative to the project root using forward slashes. Each image ID consists of `ucm_` and the first 20 hexadecimal characters of the SHA-256 of the UTF-8 path relative to `Images`. Renaming a file changes its ID. Moving the project as a whole preserves the IDs. The inventory checks uniqueness on every run.

## Land-use categories

Each of the following directories contained 100 images, all readable. The table preserves the directory names.

| Classes 1–7 | Classes 8–14 | Classes 15–21 |
| --- | --- | --- |
| agricultural | forest | overpass |
| airplane | freeway | parkinglot |
| baseballdiamond | golfcourse | river |
| beach | harbor | runway |
| buildings | intersection | sparseresidential |
| chaparral | mediumresidential | storagetanks |
| denseresidential | mobilehomepark | tenniscourt |

## Image properties

All files decoded to three-channel, unsigned 8-bit RGB data. The 137,549,530 pixels had pixel-weighted channel means of 123.4743 for red, 124.9598 for green and 114.8728 for blue. The grayscale range was 0–255.

Of the 2,100 images, 2,056 (97.90%) measured 256 × 256 pixels. The other 44 images had 16 different sizes. The summary lists each exception by path. The table reports width before height.

| Size (px) | Files | Size (px) | Files |
| --- | ---: | --- | ---: |
| 242 × 256 | 1 | 256 × 247 | 1 |
| 247 × 247 | 9 | 256 × 249 | 2 |
| 247 × 256 | 1 | 256 × 251 | 5 |
| 249 × 256 | 1 | 256 × 253 | 3 |
| 250 × 256 | 2 | 256 × 254 | 2 |
| 252 × 256 | 2 | 256 × 255 | 1 |
| 253 × 256 | 6 | 256 × 256 | 2,056 |
| 254 × 256 | 3 | 257 × 257 | 1 |
| 255 × 256 | 4 | | |

## Data integrity checks

The downloaded archive matched TorchGeo's SHA-256. All 2,125 ZIP entries passed the integrity check. Extraction checked paths, special entries and duplicate destinations before writing to a temporary directory. It validated the extracted file sizes and CRCs before placing the data in the project. A second CRC check after analysis confirmed that the extracted files remained unchanged.

OpenCV decoded every image. A separate Pillow pass confirmed the TIFF format, image dimensions, RGB mode and exact equality of the RGB pixels for all 2,100 files. The inventory uses the extension for the format label.

Duplicate detection hashes the decoded shape, data type and pixel bytes together. Both `airplane01.tif` and `airplane02.tif` have identical pixels despite differences in their metadata. This is one group of two files, or one extra copy. Both carry `is_duplicate=True`. Both contribute to the descriptive statistics and histograms. Neither is eligible for the pilot sample.

## Statistical analysis methodology

The runner inspects one file at a time. It keeps small tabular records and three arrays of histogram counts in memory. A second pass reads the valid images for analysis. Only the sample figure needs a subset of images at once.

- OpenCV decodes the original data using `IMREAD_UNCHANGED`. The reader converts BGR to RGB once with `cv2.COLOR_BGR2RGB`. No resizing, intensity adjustment or write-back occurs.
- `cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)` supplies the grayscale image. Its minimum, maximum, mean, population standard deviation and median describe the gray levels. The mean represents brightness and the population standard deviation represents within-image contrast.
- Each RGB channel has its own mean and population standard deviation. The normalized histogram sums pixel counts from every readable image into 256 bins per channel, from 0 through 255. Each channel is divided by its own pixel count, so its probabilities sum to one.
- Each image contributes once to its class averages and to the overall distribution of image statistics. The standard deviation of image means measures variation in brightness between images. Mean contrast averages the within-image standard deviations. Both use population standard deviations (`ddof=0`). Width and height extrema are computed separately.
- The RGB means in the JSON summary weight each pixel equally. Class RGB means weight each image equally. A difference in image dimensions can therefore affect the two summaries differently.
- Box plots show the median, interquartile range and whiskers extending to the most extreme observations within 1.5 interquartile ranges of the quartiles. Circles show values outside the whiskers. Orange diamonds mark the means.

### Entropy calculation

`skimage.measure.shannon_entropy(gray, base=2)` computes the Shannon entropy in bits. For each observed gray level, its probability is its pixel count divided by the total number of pixels. Entropy is the negative sum of `p × log₂(p)` over the observed levels. This describes the distribution of gray levels without measuring their spatial arrangement.

### Edge density calculation

OpenCV Canny operates on the original grayscale array with lower threshold 100 and upper threshold 200, using the default aperture and gradient norm. Edge density is `cv2.countNonZero(edges) / gray.size`. The CSV records fractions from zero to one. The chart displays percentages. The same thresholds apply to every class.

## Sampling methodology

Class names are traversed in sorted order. Candidate paths are sorted lexicographically within each class. Unreadable files and all members of exact duplicate groups are excluded from selection. A local `random.Random(42)` instance draws without replacement. The sample grid and pilot are separate draws, each initialized with the configured seed.

The four-column manifest `data/samples/pilot_samples.csv` stores identifiers and paths only. The matching rows in `dataset_inventory.csv` carry `is_pilot=True`. Exclude those rows when constructing an independent evaluation set. This stage does not assign training, validation or test partitions to the remaining images.

## Output files

| File | Contents |
| --- | --- |
| `results/metrics/dataset_inventory.csv` | One row per file with its identity, class, dimensions, encoding, size and flags |
| `results/metrics/image_statistics.csv` | Grayscale, RGB, entropy and edge statistics for each readable image |
| `results/metrics/class_statistics.csv` | Counts, class means, variation in brightness and image size bounds |
| `results/metrics/dataset_summary.json` | Counts, exceptions, duplicate groups, overall measurements, thresholds and pilot settings |
| `results/figures/dataset/` | Eight white-background PNG figures at 300 DPI |
| `data/samples/pilot_samples.csv` | Pilot file references for later stages |

## Actual observations

The table summarizes measurements across the 2,100 image records. The standard deviation column describes the dispersion of the per-image values.

| Measurement | Mean | Standard deviation | Median | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brightness (gray levels) | 123.3689 | 26.4924 | 125.0762 | 21.7894 | 200.8515 |
| Contrast (gray levels) | 41.9123 | 15.4192 | 40.4140 | 5.0717 | 89.5235 |
| Entropy (bits) | 6.8607 | 0.5600 | 6.9390 | 4.3669 | 7.8802 |
| Edge density (fraction) | 0.13009 | 0.07392 | 0.12603 | 0.00000 | 0.40060 |

| Class mean | Lowest | Highest |
| --- | --- | --- |
| Brightness | forest, 73.6348 | beach, 157.6244 |
| Contrast | agricultural, 20.2004 | harbor, 65.1558 |
| Entropy | agricultural, 6.0975 bits | mobilehomepark, 7.4424 bits |
| Edge density | beach, 4.0510% | chaparral, 23.0311% |

The class with the highest mean entropy differs from the class with the highest mean edge density. The two statistics capture different properties of the images. These measurements alone cannot establish which filter will perform best.

The pilot contains 105 distinct paths, five per class. One selected file, `mobilehomepark24.tif`, measures 253 × 256 pixels. The other 104 measure 256 × 256. Two full analysis runs produced byte-identical CSV files, including the pilot manifest.

## Limitations

- The measurements describe this aerial dataset. Generalization to other aerial datasets requires separate evidence.
- Identical pixel checks do not detect similar scenes, overlapping crops or different views of the same location. Do not place the two exact copies in separate experimental partitions.
- Keeping both original files gives their shared pixels two contributions to the descriptive statistics. The pilot excludes both to prevent a repeated scene from entering the sample.
- Canny density depends on the thresholds and spatial resolution. It measures detected edges in the originals and does not establish edge preservation after filtering.
- The statistics pipeline expects the observed 8-bit, three-channel inputs. Each image retains its own spatial dimensions. No denoising experiments were performed.

## Academic reference

Yang, Y., & Newsam, S. (2010). [Bag-of-visual-words and spatial extensions for land-use classification](https://doi.org/10.1145/1869790.1869829). ACM SIGSPATIAL GIS.
