# Aerial Image Denoising Studio

**Noise Reduction and Image Quality Enhancement in Aerial Imagery Using Digital Image Processing Techniques**

Compare Gaussian, median and bilateral filtering on the same degraded RGB aerial photograph. Explore the measured results of a separate 1,994-image evaluation in an English or Turkish desktop interface.

Developed as a CENG471 term project at Gazi University, Department of Computer Engineering, during the 2026–2027 Fall Semester.

**Authors:** Remzi Özmen and Mustafa Karasungur.
## Quick start on Windows

Use a writable folder and 64-bit Python 3.12. Read the [dataset terms and setup instructions](data/README.md) before running Setup. Setup installs dependencies and obtains the original 317 MiB archive unless you supply a local copy. Only 42 verified sample files are extracted. No study runs during startup.

```bat
Setup.bat
Run_App.bat
```

Open Dataset Explorer and select `airplane62.tif`. Generate Gaussian noise with σ = 20, seed 42 and repetition 0. In Filter Comparison choose Balanced, then Compare All Filters. On this image Bilateral leads in PSNR (28.2626 dB) and Gaussian leads in SSIM (0.7811). Switch to 5% salt-and-pepper noise to compare the same methods again.

[User guide](docs/USER_GUIDE.md) · [Reproduction protocol](docs/REPRODUCIBILITY.md) · [Dependencies and credits](THIRD_PARTY_NOTICES.md)

## Application preview

![Archived results in Analytics](screenshots/analytics.png)

[Smart Recommendation](screenshots/smart_recommendation.png) · [Settings](screenshots/settings.png)

Analytics uses the full study. The gallery lists locally available images. The recommendations use a supplied noise type and strength.

## Architecture

```mermaid
flowchart TD
    A[Local UC Merced TIFFs] --> B[Dataset Explorer]
    B --> C[Interactive studios]
    C --> D[Shared noise, filters and metrics]
    D --> F[Image comparison and export]
    A --> G[Experiment scripts]
    G --> D
    G --> H[Archived CSV and JSON]
    H --> I[Dashboard, Analytics and Recommendation]
```

## Dataset

The [UC Merced Land Use collection](https://vision.ucmerced.edu/datasets/) contains 2,100 aerial photographs in 21 classes. A pixel-identical duplicate was excluded. The local demo uses two images per class. Full reproduction needs all 2,100 original files.

## Noise Models

| Model | Recorded conditions |
| --- | --- |
| Additive Gaussian | Zero mean, σ of 5, 10, 20, 30 or 50 on the 0–255 scale |
| Salt-and-pepper | 1%, 3%, 5%, 10% or 20% of spatial positions, equal salt and pepper proportions |

## Noise Reduction Filters

Gaussian smoothing averages nearby pixels with distance-based weights. Median filtering replaces channel values with neighborhood medians. Bilateral filtering weights neighbors by both distance and color similarity.

## Image Quality Metrics

Every output is compared with its clean RGB reference. Lower mean squared error (MSE) and higher peak signal-to-noise ratio (PSNR) and structural similarity (SSIM) indicate better agreement. Positive PSNR and SSIM changes indicate gains over the noisy input. Runtime covers the filter call alone.

## Experimental Methodology

One pixel-identical duplicate was excluded. Each class supplied five pilot images, giving 105 for tuning and 1,994 distinct held-out images for evaluation. Each image had ten noise conditions. All methods received the same noisy array within each condition. See the [evaluation protocol](docs/INDEPENDENT_EVALUATION.md).

## Filter Parameter Optimization

The pilot grid covered 24 Gaussian, 4 median and 112 bilateral settings. For each filter and condition, the search selected a PSNR optimum, an SSIM optimum and a Balanced setting with the best average rank across both metrics. [Frozen parameters](config/optimized_parameters_v1.json) were reused during evaluation.

## Experimental Results

The tables use [independent evaluation summaries](results/evaluation/independent_evaluation_v1/metrics/evaluation_filter_summary.csv) for the Balanced settings. The study averaged five levels per image within each noise family, then reported mean quality and median time across images. Changes are calculated before rounding.

### Gaussian noise

| Method | PSNR (dB) | SSIM | ΔPSNR (dB) | ΔSSIM | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noisy input | 23.6114 | 0.5317 | — | — | — |
| Gaussian | 28.5803 | 0.7695 | +4.9689 | +0.2378 | 0.12723 |
| Median | 26.8619 | 0.6917 | +3.2505 | +0.1600 | 1.19892 |
| Bilateral | **30.3718** | **0.7940** | +6.7603 | +0.2622 | 1.02483 |

### Salt-and-pepper noise

| Method | PSNR (dB) | SSIM | ΔPSNR (dB) | ΔSSIM | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noisy input | 18.3894 | 0.4496 | — | — | — |
| Gaussian | 25.4703 | 0.6845 | +7.0809 | +0.2348 | 0.16058 |
| Median | **30.1444** | **0.8703** | +11.7550 | +0.4206 | 0.03880 |
| Bilateral | 21.0763 | 0.4976 | +2.6869 | +0.0479 | 0.49899 |

Bilateral filtering had the highest mean PSNR and SSIM for Gaussian noise. For salt-and-pepper noise, median filtering led on both quality measures and had the shortest median runtime. Individual images and levels can differ from these averages.

## Smart Recommendation System

Choose a tested noise condition and a priority. The application ranks the stored results by PSNR, SSIM, combined ranks, processing time or edge preservation. Class-specific summaries are available for quality and speed. Edge evidence covers two conditions across all classes. The user specifies the noise model and level.

## Statistical Analysis

All 20 paired Friedman tests and all 60 follow-up Wilcoxon comparisons were significant at α = 0.05. Holm correction was applied within each set of three pairwise comparisons. The [final analysis](docs/FINAL_ANALYSIS.md) also reports effect sizes, class differences, feature correlations and a 210-image edge subset.

## Technologies Used

Python 3.12, PySide6, NumPy, OpenCV, scikit-image, SciPy, pandas, Matplotlib and Pillow. pytest supports the included tests. See [pinned versions](requirements.txt).

## Project Structure

| Path | Purpose |
| --- | --- |
| `main.py`, `launch_app.py` | Desktop entry point and launcher |
| `app/`, `assets/` | Interface, presentation logic and icon |
| `src/` | Image processing, experiments, statistics and plotting |
| `config/` | Study settings, search grid and frozen parameters |
| `data/` | Sample manifest, split lists and local data directories |
| `results/` | Published summaries, metadata and selected figures |
| `run_*.py`, `scripts/` | Experiment entry points and workspace preparation |
| `tests/`, `docs/`, `screenshots/` | Tests, instructions, study notes and application previews |

## Manual installation

From Command Prompt in the directory containing `main.py`, run the following commands. For a local ZIP, add `--archive "path-to-archive.zip"` to the sample preparation step. The application also accepts `--dataset` with a full Images directory.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe scripts\prepare_samples.py
.venv\Scripts\python.exe main.py
```

With the environment active, `python main.py` opens the desktop. Once installed, the sample workflow works offline.

## Validation

Run these commands in the active environment after setup.

```bat
python -m pytest -q tests/test_optimization.py::test_optimization_summaries tests/test_evaluation.py::test_evaluation_summaries
python -m pytest -q tests/test_app.py::test_comparison_shares_pixels_and_region
```

The compact release checks its archived summaries against [recorded checksums](docs/compact_results.sha256). Two additional integration tests need complete study records. See the [reproduction instructions](docs/REPRODUCIBILITY.md).

## Running the Experiments

The GUI runs with the locally prepared sample. Reproducing the study requires the complete dataset. Follow the [execution order](docs/REPRODUCIBILITY.md#experiment-execution-order) in a new workspace so that the published results stay intact. The submission omits large intermediate tables that those scripts regenerate.

## Reproducibility

The [protocol](docs/REPRODUCIBILITY.md) documents the split, random seeds, shared inputs, grid search, timing and statistical tests. The [study configuration](config/experiment_config.json) records the base seed and measurement settings.

## Limitations

The study uses synthetic noise on one aerial dataset. Recommendations describe measured conditions and cannot guarantee the best result on a particular image. Edge measurements cover a subset. Processing times depend on the machine and software environment.

## References

- Yi Yang and Shawn Newsam. *Bag-Of-Visual-Words and Spatial Extensions for Land-Use Classification*. ACM SIGSPATIAL GIS, 2010. [UC Merced dataset page](https://vision.ucmerced.edu/datasets/).
- [TorchGeo UC Merced archive mirror](https://huggingface.co/datasets/torchgeo/ucmerced). The [acquisition record](docs/DATASET_ANALYSIS.md) includes the revision and checksum.
- Zhou Wang, Alan C. Bovik, Hamid R. Sheikh and Eero P. Simoncelli. [Image Quality Assessment: From Error Visibility to Structural Similarity](https://ece.uwaterloo.ca/~z70wang/research/ssim/). IEEE Transactions on Image Processing, 2004.

- C. Tomasi and R. Manduchi. [Bilateral Filtering for Gray and Color Images](https://doi.org/10.1109/ICCV.1998.710815), ICCV, 1998.
- T. Huang, G. Yang and G. Tang. [A Fast Two-Dimensional Median Filtering Algorithm](https://doi.org/10.1109/TASSP.1979.1163188), 1979.

## Rights and attribution

See [third-party notices](THIRD_PARTY_NOTICES.md) for data, software and license information. The authors have not yet selected a public license for their own code.
