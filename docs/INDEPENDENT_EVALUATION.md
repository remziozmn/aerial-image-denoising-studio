# Independent evaluation of fixed denoising parameters

## Objective

Stage 8 measures how the three baseline filters and their pilot-selected settings perform on separate UC Merced aerial photographs. The primary comparisons use the same reference and the same noisy pixels for every candidate in a given image and noise condition. The choices come from [Stage 7](PARAMETER_OPTIMIZATION.md). Evaluation scores never feed back into parameter selection.

The noise family and its intensity are given in advance. This experiment evaluates denoising under controlled Gaussian and salt-and-pepper corruption. Noise estimation and evaluation on other aerial datasets are outside the scope.

## Data separation

The [sampling study](DATASET_ANALYSIS.md) and [noise protocol](NOISE_GENERATION.md) define three disjoint manifests. The runner checks the saved file IDs, relative paths, class names, RGB dimensions, sizes and decoded pixel hashes against a fresh disk inventory. Pixel digests include array shape, type and decoded content, allowing the comparison to detect the same image stored in different files.

| Partition | Images | Purpose |
| --- | ---: | --- |
| Pilot | 105 | Five images from each of 21 classes for parameter selection and historical comparison |
| Independent evaluation | 1,994 | 94 airplane images and 95 images in each of the other 20 classes |
| Excluded | 1 | `airplane02.tif` duplicates the decoded pixels of `airplane01.tif` |
| Total | 2,100 | 2,099 distinct pixel contents |

The retained `airplane01.tif` occurs in the independent set. The excluded copy participates only in the identity check. The two active sets share no file identity or pixel content. The pilot is absent from all evaluation averages. Each evaluation file has a byte digest that the worker checks at read time and the runner checks again before completion. Native dimensions are retained throughout.

## Frozen inputs and reproducibility

The [manifest](../results/evaluation/independent_evaluation_v1/config/experiment_manifest.json) records the experiment ID `independent_evaluation_v1`, the SHA-256 fingerprints below, library versions, sample counts, the canonical sample record digest and an experiment signature. The runner copies source bytes before measurement. It checks the copies and their sources against the original hashes after the quality scan and at completion.

| Snapshot | SHA-256 of source bytes |
| --- | --- |
| [Experiment settings](../results/evaluation/independent_evaluation_v1/config/experiment_config_snapshot.json) | `67076fa66027a574a225a475452c9adc89b693bb658ffb03004a6490ef9e8a16` |
| [Pilot selections](../results/evaluation/independent_evaluation_v1/config/optimized_parameters_snapshot.json) | `6c27c6805c7d3266986f4aac9e8544ebdb6a1b8fc9f01c2aac60360d70213802` |
| [Evaluation list](../results/evaluation/independent_evaluation_v1/config/evaluation_samples_snapshot.csv) | `061fdae73e70db07013a8372d20f910d1e4be3fa1f18e17e4699b7bc7d1da162` |

The preflight checks the 140 pilot grid entries, 147,000 unique search rows and 90 recorded choices. It verifies the three sets of winner records against the exported parameter IDs and exact settings. Only the pilot grid and the frozen export determine which settings are available. No grid search runs on evaluation data.

From the project root, use the [runner](../run_independent_evaluation.py) with the existing Python environment.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\run_independent_evaluation.py
```

The same command resumes an interrupted experiment. The parent process writes a checksum and signature with each image-level checkpoint using an atomic replacement. Quality and benchmark checkpoints live in separate subdirectories. Checkpoint validation checks result IDs, expected parameter IDs, seeds, hashes, numeric fields and coverage before reuse. An incomplete record triggers new work for that image and phase. The runner refuses to mix a different experiment signature into the existing directory.

The [quality scan](../src/evaluation.py) processes one image per task with at most four tasks in flight and one OpenCV thread per process. The first 20 images provide the measured runtime estimate and stay in the final sample. The parent records elapsed time, phase progress, predicted time remaining and memory peaks in the local logs. The count in the terminal refers to distinct quality calculations. Temporary arrays contain only the noise inputs needed later by the timing phase. After verification the runner removes these arrays, retaining the numeric checkpoints and input hashes. If recovery requires a missing input, the deterministic generator must reproduce its recorded digest before timing.

## Methods and measurement units

Each of the 1,994 originals is used at ten conditions. Additive Gaussian noise has mean zero and standard deviation 5, 10, 20, 30 or 50 on the 0–255 scale. Salt-and-pepper noise affects 1%, 3%, 5%, 10% or 20% of pixels with a salt fraction of 0.5. The existing deterministic seed function uses base seed 42, image ID, noise type, numerical level and repetition index 0. Import CSV seeds as text or unsigned 64-bit integers. The seed is identical across all methods within a condition.

| Filter | Baseline | Additional roles fixed on the pilot |
| --- | --- | --- |
| Gaussian | G009, 5 × 5, σx = σy = 1 | PSNR-optimal, SSIM-optimal and Balanced |
| Median | M001, 3 × 3 | PSNR-optimal, SSIM-optimal and Balanced |
| Bilateral | B038, diameter 5, color σ 50 and spatial σ 3 | PSNR-optimal, SSIM-optimal and Balanced |

The unfiltered noisy observation provides the thirteenth method record. The original clean image is the full-reference target. The existing [OpenCV filter implementations](FILTER_IMPLEMENTATION.md) and border handling remain unchanged. All candidates start from the same read-only noisy array. The runner checks the input hash after all calls.

For each noise level the software groups identical settings within a filter. For example, the 3 × 3 median setting at 20% salt-and-pepper density serves as the baseline and all three pilot choices. One quality result and one timing group supply four method records. The `unique_result_id` combines the image ID, noise family, level and parameter ID. A vertical bar separates shared roles in the distinct result and timing tables. The expanded methods table has one criterion per row. Within one experiment a shared ID represents one observation, irrespective of how often the ID occurs in the methods table.

## Quality and timing

The [quality functions](QUALITY_METRICS.md) use RGB MSE, PSNR in decibels and channel-averaged SSIM. The data range is 255. SSIM uses an 11 × 11 Gaussian window, σ = 1.5, population covariance, the last axis for color, K1 = 0.01 and K2 = 0.03. PSNR is calculated for each image before averaging. The noise input receives one set of quality scores per image and condition. Its change fields are zero and its timing fields are empty.

- PSNR and SSIM changes subtract the noisy value from the filtered value.
- MSE reduction subtracts filtered MSE from noisy MSE. Percentage reduction divides by noisy MSE and multiplies by 100.
- A score increase or decrease requires a difference exceeding 1e-12 in magnitude. Joint improvement requires both scores to increase. Degradation means at least one decreases. Joint degradation means both decrease. Disagreement requires opposite nonzero signs. Disagreement is therefore a subset of degradation.

The [serial benchmark](../src/evaluation_benchmark.py) starts after the quality workers exit. It uses [the earlier timing protocol](BENCHMARK_METHODOLOGY.md) with one OpenCV thread, OpenCL disabled and three warm-ups per distinct parameter ID per session. Settings shared by multiple roles receive one group of five consecutive measured calls. A resumed session warms the configurations again and records the extra calls separately.

Only the prepared OpenCV call is between the two `time.perf_counter_ns()` readings. Input reading, seed replay, checksum verification, output checks, scoring and reporting are outside this interval. Family order rotates by image index and condition. Candidates rotate within a family. The original image index determines order even after resumption. All five outputs in a group must agree, and every measured input must have the same SHA-256 digest as the corresponding scored input.

All five raw durations, including outliers, are retained in milliseconds. Their population standard deviation uses `ddof=0`. The main duration is the median of those calls. The normalized duration divides that median by the image's actual megapixel count. Level and class summaries describe the distribution of the per-image medians. Baseline and optimized times refer to this evaluation session.

## Aggregation and comparisons

Each image has equal weight at a given level. The [analysis module](../src/evaluation_report.py) computes means, medians, first and third quartiles, sample standard deviations across images (`ddof=1`) and image-level rates. Class denominators use the observed 94 or 95 images. In the filter summary, the five levels of one noise family are first averaged within each image. The rates there classify these within-image mean changes. Each family and method still has 1,994 independent sample identities. The five responses of one image are repeated observations.

Within each filter and condition the baseline and each choice are paired on image ID. Reported PSNR and SSIM gains are means of signed paired differences, selected minus baseline. MSE reduction is baseline minus selected. The time ratio divides the selected median by the baseline median. A ratio above one means a longer duration. The same setting in both roles yields an exact zero gain and a time ratio of one.

The pilot comparison matches the condition, filter, parameter ID and selection rule to the [Stage 7 table](../results/optimization/grid_search_v1/metrics/baseline_vs_optimized.csv). Each reported difference is the independent mean minus the pilot mean. These are different image sets. A negative difference alone cannot establish overfitting. The group means may also reflect the particular scenes sampled, image sizes and noise realizations.

The best-method table records the best mean PSNR, SSIM and MSE separately and the fastest median filtered time. Four scopes compare the three filter families under the same rule. Two additional scopes compare all frozen settings with and without the noisy reference. Ties within 1e-12 retain all applicable method labels, with distinct parameter IDs listed once. These descriptive comparisons do not alter the frozen selections.

## Output guide

All data files are under [independent_evaluation_v1](../results/evaluation/independent_evaluation_v1/). The full archive includes all tables. The summary archive omits the three raw measurement tables and the two image-level exception lists. Both packages preserve the relative paths of the available outputs. Links to source files and earlier reports require the project checkout.

| File | Unit of observation |
| --- | --- |
| Unique quality (`evaluation_unique_quality.csv`, generated during reproduction) | One noisy input or distinct filtered output, linked to all applicable roles |
| Quality by method (`evaluation_quality_metrics.csv`, generated during reproduction) | One of 13 named method roles for each image and condition |
| Timing (`evaluation_timing.csv`, generated during reproduction) | One distinct filtered output with five raw durations and the serial order positions |
| [Level summary](../results/evaluation/independent_evaluation_v1/metrics/evaluation_noise_level_summary.csv) | One method role at one noise level |
| [Filter summary](../results/evaluation/independent_evaluation_v1/metrics/evaluation_filter_summary.csv) | One method role per noise family after averaging within images |
| [Class summary](../results/evaluation/independent_evaluation_v1/metrics/evaluation_class_summary.csv) | One level and role within one land-use class |
| [Paired comparisons](../results/evaluation/independent_evaluation_v1/metrics/evaluation_baseline_vs_optimized.csv) | One choice compared with its own filter baseline |
| Losses (`evaluation_negative_improvements.csv`, generated during reproduction) | One unique filtered output with at least one score lower than the noisy input |
| Disagreements (`evaluation_metric_disagreement.csv`, generated during reproduction) | One unique filtered output with opposite signs of change |
| [Best methods](../results/evaluation/independent_evaluation_v1/metrics/evaluation_best_methods.csv) | One comparison scope at one noise level, including ties |
| [Pilot comparison](../results/evaluation/independent_evaluation_v1/metrics/pilot_vs_evaluation.csv) | One selection rule per filter and level, matched to its pilot result |

Read the [summary](../results/evaluation/independent_evaluation_v1/metrics/evaluation_summary.json), [benchmark environment](../results/evaluation/independent_evaluation_v1/metrics/benchmark_environment.json) and [integrity report](../results/evaluation/independent_evaluation_v1/metrics/data_integrity_report.json) together. The summary counts measurements from the recorded tables. The integrity report links the input hashes to the output checksums. The [figures](../results/evaluation/independent_evaluation_v1/figures/) show means, signed changes, medians, proportions and the best frozen settings under each metric.

## Observed results

The run on 20 December 2026 used all 1,994 evaluation images, including 43 images with dimensions other than 256 × 256. The three frozen files retained the hashes recorded above. All 19,940 noisy inputs passed the quality-to-timing digest check without regeneration. The 64 distinct condition and parameter pairs covered 24 filter configurations. No evaluation image contributed to the parameter choices.

| Recorded unit | Count |
| --- | ---: |
| Noisy input records | 19,940 |
| Filtered method records, including shared roles | 239,280 |
| All method records | 259,220 |
| Distinct filtered results | 127,616 |
| Distinct quality results including noisy inputs | 147,556 |
| Measured OpenCV calls | 638,080 |
| Level, filter and class summary rows | 130, 26 and 2,730 |
| Paired comparisons and pilot comparisons | 90 each |

### Baseline and optimized settings

Each row below averages 30 paired comparisons with equal weight. Each comparison refers to one filter and known noise level with 1,994 image pairs. Settings can coincide across rules, so the three rows reuse observations. The last three columns count comparisons against that filter's own baseline.

| Pilot criterion | Mean PSNR gain (dB) | Mean SSIM gain | Both means higher | Same setting | One mean lower |
| --- | ---: | ---: | ---: | ---: | ---: |
| PSNR-optimal | +1.52969 | +0.04778 | 19 | 9 | 2 |
| SSIM-optimal | +1.36014 | +0.05307 | 19 | 10 | 1 |
| Balanced | +1.46936 | +0.05282 | 20 | 10 | 0 |

The next two tables report baseline and Balanced scores in that order. The ID refers to the fixed Balanced configuration. Gains use unrounded scores. The final column divides the Balanced duration by its baseline duration. The paired comparison CSV also provides each PSNR-optimal and SSIM-optimal result.

### Gaussian noise

| Level | Filter | ID | Mean PSNR, dB | Gain, dB | Mean SSIM | SSIM gain | Median time, ms | Time ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | Gaussian | G001 | 29.667 to 34.871 | +5.2041 | 0.8591 to 0.9350 | +0.07589 | 0.0922 to 0.0643 | 0.697 |
| 5 | Median | M001 | 30.813 to 30.813 | 0 | 0.8653 to 0.8653 | 0 | 0.0381 to 0.0381 | 1.000 |
| 5 | Bilateral | B089 | 35.348 to 37.701 | +2.3532 | 0.9312 to 0.9600 | +0.02886 | 0.2985 to 1.1041 | 3.699 |
| 10 | Gaussian | G002 | 29.094 to 30.599 | +1.5045 | 0.8365 to 0.8652 | +0.02873 | 0.0921 to 0.0642 | 0.697 |
| 10 | Median | M001 | 29.386 to 29.386 | 0 | 0.8149 to 0.8149 | 0 | 0.0378 to 0.0378 | 1.000 |
| 10 | Bilateral | B093 | 33.297 to 33.391 | +0.0936 | 0.9032 to 0.9045 | +0.00128 | 0.2983 to 1.1062 | 3.708 |
| 20 | Gaussian | G009 | 27.579 to 27.579 | 0 | 0.7649 to 0.7649 | 0 | 0.0923 to 0.0923 | 1.000 |
| 20 | Median | M001 | 26.686 to 26.686 | 0 | 0.6893 to 0.6893 | 0 | 0.0379 to 0.0379 | 1.000 |
| 20 | Bilateral | B098 | 27.167 to 29.405 | +2.2374 | 0.7030 to 0.8037 | +0.10079 | 0.2994 to 1.1117 | 3.714 |
| 30 | Gaussian | G015 | 26.013 to 26.016 | +0.0034 | 0.6831 to 0.6851 | +0.00196 | 0.0939 to 0.1816 | 1.934 |
| 30 | Median | M002 | 24.451 to 24.708 | +0.2567 | 0.5743 to 0.6010 | +0.02676 | 0.0383 to 0.6226 | 16.256 |
| 30 | Bilateral | B078 | 21.610 to 27.127 | +5.5167 | 0.4545 to 0.7226 | +0.26811 | 0.3041 to 0.6587 | 2.166 |
| 50 | Gaussian | G022 | 23.307 to 23.837 | +0.5295 | 0.5406 to 0.5973 | +0.05678 | 0.0937 to 0.2287 | 2.441 |
| 50 | Median | M003 | 21.058 to 22.717 | +1.6597 | 0.4100 to 0.4880 | +0.07800 | 0.0379 to 5.2534 | 138.611 |
| 50 | Bilateral | B110 | 15.562 to 24.236 | +8.6738 | 0.2302 to 0.5790 | +0.34877 | 0.2988 to 1.1143 | 3.729 |

### Salt-and-pepper noise

| Level | Filter | ID | Mean PSNR, dB | Gain, dB | Mean SSIM | SSIM gain | Median time, ms | Time ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | Gaussian | G002 | 28.504 to 29.437 | +0.9334 | 0.8223 to 0.8529 | +0.03057 | 0.0919 to 0.0641 | 0.697 |
| 1% | Median | M001 | 31.593 to 31.593 | 0 | 0.8877 to 0.8877 | 0 | 0.0378 to 0.0378 | 1.000 |
| 1% | Bilateral | B028 | 24.991 to 26.363 | +1.3720 | 0.7602 to 0.8044 | +0.04416 | 0.2982 to 0.1943 | 0.652 |
| 3% | Gaussian | G009 | 26.805 to 26.805 | 0 | 0.7466 to 0.7466 | 0 | 0.0922 to 0.0922 | 1.000 |
| 3% | Median | M001 | 31.319 to 31.319 | 0 | 0.8850 to 0.8850 | 0 | 0.0378 to 0.0378 | 1.000 |
| 3% | Bilateral | B056 | 20.467 to 23.218 | +2.7513 | 0.5332 to 0.6226 | +0.08938 | 0.2984 to 0.3027 | 1.014 |
| 5% | Gaussian | G015 | 25.611 to 25.618 | +0.0069 | 0.6856 to 0.6866 | +0.00108 | 0.0936 to 0.1814 | 1.938 |
| 5% | Median | M001 | 31.011 to 31.011 | 0 | 0.8820 to 0.8820 | 0 | 0.0379 to 0.0379 | 1.000 |
| 5% | Bilateral | B084 | 18.298 to 21.917 | +3.6189 | 0.4030 to 0.5140 | +0.11103 | 0.3039 to 0.6532 | 2.150 |
| 10% | Gaussian | G022 | 23.517 to 23.786 | +0.2691 | 0.5732 to 0.6096 | +0.03635 | 0.0941 to 0.2297 | 2.441 |
| 10% | Median | M001 | 30.040 to 30.040 | 0 | 0.8720 to 0.8720 | 0 | 0.0386 to 0.0386 | 1.000 |
| 10% | Bilateral | B084 | 15.324 to 18.819 | +3.4948 | 0.2463 to 0.3546 | +0.10833 | 0.3100 to 0.6653 | 2.146 |
| 20% | Gaussian | G023 | 20.838 to 21.706 | +0.8675 | 0.4346 to 0.5266 | +0.09202 | 0.0945 to 0.2326 | 2.460 |
| 20% | Median | M001 | 26.759 to 26.759 | 0 | 0.8248 to 0.8248 | 0 | 0.0387 to 0.0387 | 1.000 |
| 20% | Bilateral | B084 | 12.331 to 15.065 | +2.7343 | 0.1366 to 0.1923 | +0.05566 | 0.3107 to 0.6681 | 2.150 |

### Which settings performed best

Among all frozen settings, bilateral filtering had the highest mean PSNR and lowest mean MSE at all five Gaussian levels. It also had the highest mean SSIM at σ = 5, 10, 20 and 30. At σ = 50 the Gaussian setting G022 had the highest mean SSIM (0.5973), while bilateral B110 produced the highest mean PSNR (24.236 dB). These conclusions refer to averages over the 1,994 aerial photographs.

The 3 × 3 median filter M001 had the highest mean PSNR and SSIM and the lowest mean MSE at all five salt-and-pepper levels. All three pilot rules kept this baseline setting. Even at 20% impulse density it achieved a mean PSNR of 26.759 dB and mean SSIM of 0.8248. M001 also had the shortest median processing time among all frozen settings at every level. See the [summary table](../results/evaluation/independent_evaluation_v1/figures/12_evaluation_summary_table.png) for the individual IDs.

### Time and quality

Four Balanced choices were faster than their corresponding baselines, 16 were slower and ten shared the same measurement. At Gaussian σ = 50, B110 raised mean PSNR by 8.674 dB and mean SSIM by 0.3488. Its median time increased from 0.2988 to 1.1143 ms. At the same level, changing the median kernel from 3 × 3 to 7 × 7 increased the median time from 0.0379 to 5.2534 ms, a ratio of 138.61. The median filter gained 1.660 dB and 0.0780 in SSIM. For bilateral filtering at 1% salt-and-pepper density, B028 reduced duration from 0.2982 to 0.1943 ms and improved both means compared with B038.

### Negative changes and metric disagreement

The reference determines the meaning of a gain. Relative to its own baseline, the PSNR-optimal Gaussian filter lost 0.006582 in mean SSIM at Gaussian σ = 10 and 0.008507 at σ = 20. The SSIM-optimal Gaussian filter lost 0.061036 dB at 1% salt-and-pepper density. No Balanced comparison lowered either group mean, but 9,231 of the 59,820 individual Balanced comparisons with baseline lost at least one score. A further 19,940 were identical because the same setting served both roles. The remaining 30,649 improved both scores.

Mean MSE increased in five Balanced comparisons. These were Gaussian filtering at Gaussian σ = 30 and 50, median filtering at Gaussian σ = 30, and Gaussian filtering at 5% and 10% impulse density. PSNR applies a logarithm to each image's MSE before averaging. An improvement in mean PSNR can therefore coincide with a higher arithmetic mean MSE.

Relative to the noisy input, 27,631 of the 127,616 distinct filtered results (21.65%) lost at least one metric. Both scores fell in 15,953 cases. The other 11,678 (9.15% of distinct filtered results) had opposing signs. PSNR rose while SSIM fell in 8,819 and PSNR fell while SSIM rose in 2,859. Expanded role counts are higher because settings can be shared.

For the 59,820 Balanced observations, 52,274 improved both scores over the noisy input. Both scores fell in 2,463 cases and the signs differed in 5,083. Two condition-level examples show why both comparisons matter.

- At Gaussian σ = 5, median M001 lost 3.3513 dB and 0.0321 SSIM against the noisy input. All selection rules used the same median setting.
- At 1% salt-and-pepper density, bilateral B028 gained 1.0164 dB and lost 0.01065 SSIM against the noisy input. The scores moved in opposite directions on 946 of 1,994 images (47.44%). Only 864 images improved on both scores. Both of the group means were higher than those of the bilateral baseline.

### Pilot and independent samples

The following differences use the exact same fixed parameters on the two samples. Each row averages 30 condition and filter pairs. A positive difference means the independent sample mean was higher.

| Pilot criterion | Mean PSNR difference (dB) | Mean SSIM difference | Lower PSNR means | Lower SSIM means |
| --- | ---: | ---: | ---: | ---: |
| PSNR-optimal | −0.01706 | +0.00830 | 18 | 1 |
| SSIM-optimal | −0.01700 | +0.00804 | 20 | 1 |
| Balanced | −0.01205 | +0.00831 | 18 | 1 |

The [Balanced differences](../results/evaluation/independent_evaluation_v1/figures/10_pilot_vs_evaluation.png) ranged from −0.23604 to +0.23608 dB and from −0.00017 to +0.01295 SSIM. The lowest PSNR difference occurred for Gaussian filtering at 20% impulse density. The largest occurred for median filtering at 1%. The changes are descriptive and include variation in content and sampling between the 105 pilot and 1,994 evaluation images.

## Computational cost and checks

The successful process used Windows 10, an Intel Core i7-11800H, 16 GiB of memory, Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0 and scikit-image 0.26.0. The largest recorded worker peak was 142.88 MiB. The parent process peaked at 151.25 MiB during scanning and 905.41 MiB including table validation and reporting. These are per-process peaks.

| Interval | Wall time |
| --- | ---: |
| First 20 images, included in the quality pass | 16.544 s |
| Initial projection for the complete quality pass | 1,649.465 s |
| Measured quality pass including pool shutdown | 1,248.883 s |
| Serial timing session including preparation and checks | 333.268 s |
| Runner including preflight and reporting | 1,625.789 s |
| Full successful process including imports and startup | 1,627.778 s |

These intervals overlap. The total excludes an initial startup attempt that stopped at the Windows memory counter before any result was saved, subsequent verification, documentation and archiving. The successful pass reused zero quality or timing checkpoints. One serial session used 72 warm-up calls and no restart warm-ups. Each family occupied each position 664 or 665 times per condition. The measured durations include no outlier removal.

A separate check read the stored CSVs and verified sample identities, condition and role coverage, input digests, quality changes, time statistics, class summary values, timing ratios and pilot differences. The full test suite also rebuilt the derived tables from the saved rows. Running the command after completion verified all 11 CSVs and 12 figures against their recorded hashes and returned the original report without repeating measurements.

## Limitations

The dataset contains aerial imagery from one land-use collection. The results are limited to this aerial collection and the tested synthetic noise. The synthetic corruption is known and a single deterministic realization is used per image and condition. The observed advantages apply to the frozen candidates and the tested levels. Individual images and land-use classes may respond differently. A high mean score does not guarantee improvement on every image.

The same aerial photographs appear at multiple levels and in several methods. Comparisons share noise inputs and sometimes the exact same filtered output. The method row count is therefore larger than the number of distinct observations. The recorded duration ratios depend on hardware, build and background activity. No hypothesis tests, significance claims, automatic noise identification, parameter retuning or edge-preservation measurements are part of this stage.
