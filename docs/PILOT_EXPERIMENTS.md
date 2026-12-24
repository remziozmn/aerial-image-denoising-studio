# Comprehensive pilot experiments

## Purpose and sampling

Stage 6 measures how three fixed filters affect RGB image quality and processing time over ten noise conditions. The pilot will support parameter selection in a later stage. Its results describe these 105 images and the specified noise draws.

The [pilot manifest](../data/samples/pilot_samples.csv) contains five images from each of 21 UC Merced land-use classes. Seed 42 reproduces the same selection from the saved inventory after excluding duplicate groups. The runner checks that the three manifests cover all 2,100 inventory records exactly once by ID and path. The 1,994 evaluation images remain unused for denoising and parameter selection. The excluded file is the duplicate recorded in the [noise study](NOISE_GENERATION.md). Neither partition enters the image reader here.

Each TIFF keeps its original size. The image `mobilehomepark24.tif` has width 253 and height 256. The other 104 images have width and height 256. All use three unsigned 8-bit RGB channels.

## Experimental design

The [configuration snapshot](../results/pilot/baseline_v1/config/experiment_config_snapshot.json) records the settings of `baseline_v1`, including the SSIM constants from the metric module. All filters use the [Stage 4 implementation](FILTER_IMPLEMENTATION.md).

| Component | Fixed settings |
| --- | --- |
| Gaussian noise | Mean 0, intensity standard deviations 5, 10, 20, 30 and 50 |
| Salt-and-pepper noise | Densities 1%, 3%, 5%, 10% and 20%, salt ratio 0.5 |
| Gaussian filter | 5 × 5 kernel with horizontal and vertical standard deviations of 1.0 px |
| Median filter | 3 × 3 window |
| Bilateral filter | Diameter 5 px, color sigma 50.0 and spatial sigma 3.0 px |

For each original the runner finishes all ten conditions before reading the next file. The noise generator derives an integer seed from base seed 42, image ID, noise type, numeric level and repetition index 0. A single draw supplies the same read-only array to all three filters. Each seed and SHA-256 digest of the noisy RGB bytes must match the corresponding Stage 3 record. The runner also checks the original and noisy inputs for modification. No filtered images are saved.

## Quality and timing

The [quality functions](QUALITY_METRICS.md) use the original as the reference for the noisy and three filtered candidates. MSE and PSNR cover all channels with an intensity range of 255. SSIM uses the library average across RGB channels, Gaussian weights, sigma 1.5, an 11 × 11 window, population covariance, K1 of 0.01 and K2 of 0.03. Paired PSNR and SSIM changes subtract the noisy score from the filtered score. Percentage MSE reduction divides the noisy error minus the filtered error by the noisy error and multiplies by 100.

The [benchmark](BENCHMARK_METHODOLOGY.md) runs serially with one OpenCV thread and OpenCL disabled. Each filter receives three untimed warm-up calls on the first noisy array in the session. Only the prepared OpenCV call lies between two readings of `time.perf_counter_ns()`. For each image, condition and filter, the runner retains five raw durations and checks the five RGB outputs for exact equality before scoring the first. Each order rotates by image and condition index. At every level each filter occupies each of the three positions exactly 35 times.

The primary timing observation is the median of five calls, normalized by the spatial pixel count in millions for the per-megapixel measure. Standard deviation within these five calls uses `ddof=0`. Timing outliers remain in the data. The five calls repeat the same input and do not increase the number of image samples.

## Reproduction and output integrity

Run the following command from the project root after completing the previous stages.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\run_pilot_experiments.py
```

The runner marks the [pilot summary](../results/pilot/baseline_v1/metrics/pilot_summary.json) incomplete before measurement. It writes a temporary JSON checkpoint after every complete image and publishes it by renaming the file. On interruption, finished images remain in `checkpoints/`. A fresh launch starts a new session, replaces tables and never appends measurements from another run. Success removes the temporary per-image records. Only a complete summary after validation and plotting identifies a finished run. Keep CSV seeds as text or unsigned 64-bit integers.

## Statistical aggregation

The [level summary](../results/pilot/baseline_v1/metrics/pilot_noise_level_summary.csv) gives equal weight to 105 per-image observations in each of 40 groups. The [class summary](../results/pilot/baseline_v1/metrics/pilot_class_summary.csv) uses five observations per group. The [filter summary](../results/pilot/baseline_v1/metrics/pilot_filter_summary.csv) combines five levels within each noise type and filter. Its 525 rows of input per group represent repeated conditions on 105 images. Gaussian sigma and impulse density remain separate throughout the quality analysis.

PSNR is averaged on the dB scale after each image is scored. Sample standard deviations across observations use `ddof=1`. The first and third quartiles are the linearly interpolated 25th and 75th percentiles. Time statistics summarize the condition medians. The noisy baseline has blank time and success-rate fields and zero changes. Only filtered rows contribute to improvement and degradation rates.

## Negative changes, disagreement and ties

Absolute changes at or below 1e-12 in their own units count as zero. The [negative cases](../results/pilot/baseline_v1/metrics/pilot_negative_improvements.csv) include every filtered observation with at least one decrease beyond this tolerance. The [disagreement file](../results/pilot/baseline_v1/metrics/pilot_metric_disagreement.csv) requires opposite nonzero signs. Its rows are a subset of the negative cases. Joint improvement requires both changes to be positive.

The [best methods table](../results/pilot/baseline_v1/metrics/pilot_best_methods.csv) has two scopes. The ten `noise_level` rows compare only the three filters on mean PSNR, mean SSIM, mean MSE and median processing time. The 1,050 `image` rows compare PSNR and SSIM with the noisy candidate included. Ties within 1e-12 of the optimum keep every method, separated by `|`. The summary counts tied sets as distinct outcomes. The last figure includes all four candidates in each comparison. These are descriptive results, with no significance tests or automatic recommendations.

## Cross-validation with Stage 5

The [cross-validation record](../results/pilot/baseline_v1/metrics/cross_validation_stage5.json) covers all 40 earlier rows. The overlap comprises `airplane19.tif`, `forest20.tif`, `beach03.tif`, `harbor44.tif` and `chaparral69.tif` at Gaussian σ = 20 and salt-and-pepper density 5%, with four candidates per condition. Image ID, noise type, numeric level, method, integer seed and filter parameters matched exactly. The absolute tolerance for the seven score and change fields was 1e-10 with zero relative tolerance. The maximum observed difference was zero in every field. Durations were excluded from this comparison.

All 4,200 PSNR scores also matched OpenCV within 1e-8 dB. The maximum absolute difference was about 7.11 × 10⁻¹⁵ dB.

## Measured results

The [quality CSV](../results/pilot/baseline_v1/metrics/pilot_quality_metrics.csv) contains 1,050 noisy and 3,150 filtered evaluations. The [timing CSV](../results/pilot/baseline_v1/metrics/pilot_timing.csv) contains 3,150 groups and 15,750 raw durations, excluding nine warm-up calls. For each noise type the counts are 525 noisy and 1,575 filtered evaluations. Each level contains 105 originals, 105 noisy scores and 315 filtered scores.

### Mean PSNR and Structural Similarity (SSIM)

Each pair gives mean PSNR in dB followed by mean RGB SSIM. Exact values and quartiles are available in the level CSV. Bold identifies the highest means for these pilot images. Both metrics selected the same filter at each level.

| Noise | Level | Noisy | Gaussian | Median | Bilateral |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | σ = 5 | 34.157 / 0.8934 | 29.617 / 0.8513 | 30.630 / 0.8583 | **35.380 / 0.9320** |
| Gaussian | σ = 10 | 28.162 / 0.7190 | 29.054 / 0.8278 | 29.269 / 0.8059 | **33.342 / 0.9025** |
| Gaussian | σ = 20 | 22.199 / 0.4731 | **27.570 / 0.7541** | 26.639 / 0.6763 | 27.178 / 0.6953 |
| Gaussian | σ = 30 | 18.770 / 0.3351 | **26.028 / 0.6704** | 24.434 / 0.5594 | 21.586 / 0.4433 |
| Gaussian | σ = 50 | 14.668 / 0.1968 | **23.351 / 0.5263** | 21.048 / 0.3940 | 15.517 / 0.2195 |
| Salt-and-pepper | 1% | 25.392 / 0.8111 | 28.478 / 0.8133 | **31.357 / 0.8816** | 25.031 / 0.7571 |
| Salt-and-pepper | 3% | 20.621 / 0.5695 | 26.819 / 0.7358 | **31.108 / 0.8788** | 20.511 / 0.5257 |
| Salt-and-pepper | 5% | 18.396 / 0.4302 | 25.652 / 0.6739 | **30.861 / 0.8758** | 18.338 / 0.3943 |
| Salt-and-pepper | 10% | 15.384 / 0.2614 | 23.590 / 0.5610 | **29.978 / 0.8659** | 15.364 / 0.2382 |
| Salt-and-pepper | 20% | 12.381 / 0.1423 | 20.951 / 0.4227 | **26.780 / 0.8177** | 12.377 / 0.1301 |

At Gaussian σ = 20, Gaussian filtering had higher mean PSNR than bilateral filtering, while bilateral filtering had lower mean MSE (125.999 versus 140.628). The logarithm in PSNR changes how images with different errors contribute to a group mean. This explains how the rankings can differ. The lowest mean MSE came from bilateral filtering at Gaussian σ = 5, 10 and 20, Gaussian filtering at σ = 30 and 50, and median filtering at all impulse densities.

### Changes relative to the noisy candidate

| Noise | Comparisons | Both improved | Both degraded | PSNR up, SSIM down | PSNR down, SSIM up | Either zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian | 1,575 | 1,271 | 200 | 15 | 89 | 0 |
| Salt-and-pepper | 1,575 | 966 | 488 | 117 | 4 | 0 |
| All paired comparisons | 3,150 | 2,237 | 688 | 132 | 93 | 0 |

At least one metric fell in 913 comparisons (28.98%). PSNR fell in 781 (24.79%) and SSIM in 820 (26.03%). The two signs disagreed in 225 cases (7.14%). All 525 bilateral outputs under impulse noise lost SSIM, including 57 that gained PSNR. At Gaussian σ = 5, Gaussian and median filtering decreased both mean scores relative to the noisy input.

### Image-level best scores

| Noise and metric | Noisy | Gaussian | Median | Bilateral |
| --- | ---: | ---: | ---: | ---: |
| Gaussian PSNR | 28 | 269 | 3 | 225 |
| Gaussian SSIM | 26 | 295 | 0 | 204 |
| Salt-and-pepper PSNR | 9 | 1 | 515 | 0 |
| Salt-and-pepper SSIM | 26 | 0 | 499 | 0 |

Each row covers 525 image–level pairs. There were no ties within tolerance. The noisy candidate had the highest PSNR in 37 cases and the highest SSIM in 52. These two counts can include the same image and level.

### Timing and hardware limitations

The [environment record](../results/pilot/baseline_v1/metrics/benchmark_environment.json) reports Windows 10 build 19045, an Intel Core i7-11800H with 8 physical cores and 16 logical processors, 16 GiB RAM, Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0 and scikit-image 0.26.0. The image loop took 95.745 s. The runner took 105.918 s with preflight, reporting and figure generation. Process time including interpreter startup and imports was 107.932 s.

| Filter | Gaussian median (ms) | Salt-and-pepper median (ms) | All 1,050 condition medians (ms) | Median ms/MP |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 0.0924 | 0.0926 | 0.0925 | 1.41144 |
| Median | 0.0384 | 0.0384 | 0.0384 | 0.58594 |
| Bilateral | 0.2995 | 0.2991 | 0.2992 | 4.56696 |

The median filter had the lowest median duration at all ten levels on this machine. Background activity, CPU state and the OpenCV build can affect these short intervals. Nearly all scenes have the same dimensions, so the normalized values provide little evidence about scaling to larger images.

### Figures

The [15 pilot figures](../results/pilot/baseline_v1/figures/) show level means (01–04), paired changes (05–08), duration distributions and PSNR versus time (09–10), improvement and disagreement rates (11–12), class changes (13–14) and the [summary table](../results/pilot/baseline_v1/figures/15_baseline_summary.png). The two heatmaps share a zero-centered color scale. Each cell represents just five originals. At Gaussian σ = 20, for example, the median filter had a mean SSIM change of −0.0172 in agricultural scenes despite a positive overall mean change.

## Implications for later parameter selection

Keep separate noise types and levels in the future search. Include the noisy candidate as a reference, especially under weak Gaussian noise. Review score changes jointly with processing time and the frequency of degradation. The loss of SSIM with bilateral filtering under impulse noise and the differing MSE and PSNR rankings at σ = 20 deserve specific checks. Inspect class variation without choosing settings from isolated five-image groups.

These five images per class, a single noise draw per condition and one fixed setting per method limit generalization. Reusing the same images at several levels creates paired observations. Selection on this pilot will require an independent final evaluation. No parameter optimization, statistical significance claim or experiment on the held-out images is part of this stage.
