# Filter parameter optimization

## Objective and scope

Stage 7 chooses settings for each of three existing filters at ten known noise conditions. It uses only the 105 pilot images. The synthetic noise type and its intensity are supplied by the experiment. This workflow does not detect unknown real-world noise.

Each of the 21 land-use classes contributes five images. The pilot has already informed the baseline analysis and now serves as the parameter selection set. The 1,994 independent evaluation images remain reserved and unopened. The duplicate excluded during dataset preparation stays outside both active sets. See the [pilot study](PILOT_EXPERIMENTS.md) for the sampling design.

## Search space

The [search configuration](../config/optimization_config.json) defines `grid_search_v1`. The [baseline configuration](../config/experiment_config.json) remains unchanged. The grid uses a Cartesian product in the listed order. IDs increase from 001 within each filter family. Each member of the [parameter grid](../results/optimization/grid_search_v1/metrics/parameter_grid.csv) records its exact OpenCV settings, neighborhood width and baseline flag.

| Filter | Settings tested | Candidates | Baseline |
| --- | --- | ---: | --- |
| Gaussian | Width 3, 5, 7 or 9 px and spatial σ of 0.5, 0.8, 1, 1.5, 2 or 2.5 px | 24 | G009, width 5 and σ = 1 |
| Median | Width 3, 5, 7 or 9 px | 4 | M001, width 3 |
| Bilateral | Diameter 3, 5, 7 or 9 px, color σ of 15, 25, 50, 75, 100, 150 or 200 and spatial σ of 1, 3, 5 or 10 px | 112 | B038, diameter 5, color σ = 50 and spatial σ = 3 |

Gaussian filtering uses one spatial σ on both axes. Kernel size and σ allow a comparison of the extent and strength of local averaging. The median grid changes the number of samples contributing to a local rank. The bilateral grid varies neighborhood extent, color sensitivity and spatial weighting. The same settings apply across all classes. Each search includes the corresponding baseline. For an explanation of how the filters treat colors and edges, see [Filter implementation](FILTER_IMPLEMENTATION.md).

The runner evaluates the complete discrete grid, including distinct parameters that happen to produce the same score. Independent axes and array order determine candidate IDs. A maximum at a grid boundary describes the tested range only.

## Experimental design and reproducibility

1. Verify the existing pilot manifests and inventory records. Validate the 4,200 Stage 6 quality rows and 3,150 timing groups. Check the experiment settings against the Stage 6 snapshot.
2. For each pilot image, retain its native RGB dimensions and `uint8` representation. Check the decoded type and size against the inventory.
3. Use the existing deterministic generator with seed 42 and repetition index 0. The two noise families use Gaussian standard deviations 5, 10, 20, 30 and 50, and salt-and-pepper densities 1%, 3%, 5%, 10% and 20%. The Gaussian mean is zero and the salt fraction is 0.5.
4. Verify the seed and digest of each noisy RGB array against the recorded noise reference. Compute its scores once. All 140 settings use that same read-only array. Each candidate starts from the noisy input. Check the input digest again after filtering.
5. Compute full-reference MSE, PSNR and RGB SSIM with the unchanged [quality functions](QUALITY_METRICS.md). The original is the reference throughout. The fixed range is 255. SSIM uses the last axis for channels, Gaussian weights, σ of 1.5, an 11 × 11 window, population covariance, K1 of 0.01 and K2 of 0.03.
6. Subtract the noisy PSNR and SSIM from the candidate values. Subtract candidate MSE from noisy MSE and divide that reduction by noisy MSE for the percentage. Keep all signed changes at full precision.
7. Compare the baseline rows and the noisy inputs with [Stage 6](../results/pilot/baseline_v1/metrics/pilot_quality_metrics.csv). Numeric comparisons use absolute tolerance 1e-10 and zero relative tolerance. Compare integer seeds as text. Parse JSON settings before comparison so equivalent numeric encodings such as 50 and 50.0 agree. Timing does not enter this check.

### Running and resuming the search

From the project root in PowerShell, run

```powershell
.\.venv\Scripts\python.exe -X utf8 .\run_parameter_optimization.py
```

The [runner](../run_parameter_optimization.py) uses the existing environment. Outputs are isolated under [results/optimization/grid_search_v1](../results/optimization/grid_search_v1/). The `config` subdirectory holds copies of the two input configurations. For the final results check `status` in [optimization_summary.json](../results/optimization/grid_search_v1/metrics/optimization_summary.json).

The [search module](../src/optimization.py) processes one image per task with at most four workers and one OpenCV thread per worker. The parent process writes results. The first group of five images is timed and kept. The initial estimate extrapolates its elapsed wall time by a factor of 21. Worker startup and the partially occupied second batch of that five-image group can affect the extrapolation. The remaining images proceed without additional approval.

One NPZ checkpoint per image holds all 1,400 score rows, their checksum, the input arrays needed by the later benchmark and a configuration signature. The signature covers the experiment and search settings, effective SSIM constants, repetition index, ordered pilot records, candidate definitions, noise references and scientific library versions. The parent writes to a temporary file before replacing the checkpoint. Only complete records with matching signatures, keys, seeds, image dimensions, input digests and checksums are reused. A truncated or incompatible checkpoint causes that image to be computed again. The output tables are rebuilt from the validated checkpoints in pilot order. An interrupted search can therefore resume with the same command without duplicating completed rows.

The cached noisy arrays allow the serial timing pass to use the same pixels without any new noise draws. No filtered images are saved. Checkpoints remain local and are excluded from the distribution archive. Repeating the command after a successful run reuses valid search records and starts a fresh serial timing session.

## Statistical aggregation

The raw table (`optimization_raw_results.csv`, generated during reproduction) has one key per image, noise type, level and parameter ID. Each [parameter summary](../results/optimization/grid_search_v1/metrics/optimization_parameter_summary.csv) gives equal weight to 105 images. It reports arithmetic mean MSE, means, medians and sample standard deviations of PSNR and SSIM, and mean changes from the noisy input. PSNR is averaged after each image has been scored in dB. Between-image standard deviations use `ddof=1`.

Rates use 105 as the denominator for a single candidate and condition. Improvements require a positive change greater than 1e-12. Joint improvement requires both scores to increase. Disagreement requires strictly opposite signs beyond that tolerance. Tiny changes within the tolerance count as zero for rate calculations. Selection uses unrounded scores.

## Three selection criteria

Within each filter, noise type and level, [the selection code](../src/optimization_report.py) applies three criteria. Neighborhood size means the Gaussian or median kernel width, or the bilateral diameter. The parameter ID is the final deterministic tie-break.

- **PSNR-optimal** maximizes mean PSNR. Ties favor higher mean SSIM, smaller neighborhoods and then ascending ID.
- **SSIM-optimal** maximizes mean SSIM. Ties favor higher mean PSNR, smaller neighborhoods and then ascending ID.
- **Balanced** ranks the candidates separately on mean PSNR and mean SSIM. Each ranking starts at 1 for the highest score and assigns the average rank to equal scores. The selected candidate minimizes

$$
R_{\mathrm{balanced}}(p)=\frac{R_{\mathrm{PSNR}}(p)+R_{\mathrm{SSIM}}(p)}{2}.
$$

Balanced ties favor higher mean SSIM, then higher mean PSNR, smaller neighborhoods and ascending ID. This is a project-specific ordinal rule. It gives equal weight to the two ranking positions and ignores the size of the gaps between their scores. A rank among four median settings cannot be directly compared with a rank among 112 bilateral settings. No time measurement or evaluation result enters selection.

### Comparing selections

The [comparison table](../results/optimization/grid_search_v1/metrics/baseline_vs_optimized.csv) keeps all 90 choices even when multiple criteria select the same ID. PSNR and SSIM gains subtract the filter baseline from the selected score. MSE reduction subtracts selected MSE from baseline MSE. The noisy columns retain the separate comparison against leaving the image unfiltered. Negative changes are retained. The fields marked `min` and `max` in the selection tables identify search axes at their tested endpoints.

## Timing methodology

After the worker pool closes, the parent runs the [benchmark](BENCHMARK_METHODOLOGY.md) with one OpenCV thread and OpenCL disabled. Each distinct selected or baseline parameter ID receives three untimed warm-up calls in this session. A noise condition and parameter ID identify a single benchmark group per image. The `roles` field records every selection criterion sharing that group, with `|` between names. The comparison table links each role to a `benchmark_id`.

The three filter families rotate positions across images at each level. The candidates within a family also rotate. Each timed group uses five calls of the same prepared OpenCV filter. Only the filtering call is between the two `time.perf_counter_ns()` readings. All five output arrays must match. The within-group standard deviation uses `ddof=0` and the primary observation is the median. The [timing summary](../results/optimization/grid_search_v1/metrics/optimized_timing_summary.csv) aggregates those 105 medians per configuration and condition. The original Stage 6 times remain historical. Timing changes subtract the newly measured baseline from the selected duration, so a positive value means a slower call.

## Reading the figures and tables

The Stage 7 results archive preserves the project paths for the configuration files, tables, reports and figures in this study. Extract it before following the links. References to the Python source, earlier stage reports and the Stage 6 CSV require the full project. The archive excludes image data, local checkpoints and the Python environment.

The [figure directory](../results/optimization/grid_search_v1/figures/) contains English PNGs at 300 DPI. The plotted values describe this pilot sample. The CSVs retain the full precision of the measurements.

| Figures | How to read them |
| --- | --- |
| 01–02 | Each Gaussian heatmap has 24 cells. Orange outlines identify the maximum before rounding. Each metric shares a scale across all ten panels. |
| 03–04 | Each median curve follows one noise level through four kernel widths. The vertical axis reports the average across 105 images. |
| 05–07 | The bilateral curves average equally over all settings of the two other parameters for each noise level. One color σ point averages 16 settings, one spatial σ point averages 28, and one diameter point averages 28. These marginal means can hide interactions. Selection uses the full three-parameter grid. |
| 08–11 | Compare the noisy reference, the fixed baseline and the Balanced selection. The strip below each panel gives signed changes from that filter's baseline. |
| 12–13 | Read [times by role](../results/optimization/grid_search_v1/figures/12_selected_parameters_processing_time.png) alongside the [Balanced quality gains](../results/optimization/grid_search_v1/figures/13_optimization_gain_heatmap.png). The two quality metrics have separate scales centered on zero. |
| 14 | Each noise level has separate PSNR and SSIM panels. The horizontal axis uses a shared logarithmic scale for median duration. Vertical scales vary by panel. Shared choices appear once per condition. Some near-identical values overlap. The timing summary gives exact coordinates. |
| 15 | The [Balanced settings table](../results/optimization/grid_search_v1/figures/15_optimized_parameter_summary.png) lists the kernel width and common σ, median width, or bilateral diameter and both σ values. |

The [PSNR](../results/optimization/grid_search_v1/metrics/best_psnr_parameters.csv), [SSIM](../results/optimization/grid_search_v1/metrics/best_ssim_parameters.csv) and [Balanced](../results/optimization/grid_search_v1/metrics/best_balanced_parameters.csv) selections each include all filter and condition pairs, improvement rates, boundary flags and ranks. The individual timings (`optimized_timing.csv`, generated during reproduction) retain order positions, five durations and summary statistics. Import the seed columns in all CSVs as strings or unsigned 64-bit integers.

## Computational cost and verification

The run on 20 December 2026 used four worker processes for quality scoring. The [recorded environment](../results/optimization/grid_search_v1/metrics/benchmark_environment.json) lists Windows 10, an Intel Core i7-11800H with eight physical cores, 16 GiB of RAM, Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0 and scikit-image 0.26.0. OpenCV used one thread per process. The serial check of G001, M001 and B001 on the first completed image's first noise condition matched the worker scores exactly.

| Measurement | Wall time |
| --- | ---: |
| First five pilot images, 7,000 evaluations included in the search | 77.359 s |
| Initial estimate for 105 images | 1,624.533 s |
| Completed quality search including worker shutdown | 1,238.122 s |
| Serial timing session including warm-up and checks | 17.605 s |
| Runner including preflight, aggregation, timing and initial figures | 1,273.356 s |
| Whole process including interpreter startup and imports | 1,275.047 s |

The measured search finished 386.411 seconds before the initial estimate. The runner and whole-process measurements include the search and serial session. They exclude the subsequent figure review, revision of Figure 14, tests and archive verification.

The complete grid contained 25,200 Gaussian, 4,200 median and 117,600 bilateral evaluations. Each of the 1,050 noisy inputs contributed 140 rows. The [Stage 6 comparison](../results/optimization/grid_search_v1/metrics/cross_validation_stage6.json) matched all 3,150 filtered and 1,050 noisy rows with no differences in the checked fields. There were 1,400 groups of 105 scores, 90 selections and 30 baseline references.

The 120 timing roles reduced to 64 distinct condition and parameter pairs covering 24 parameter IDs. There were 72 warm-up calls and 6,720 image-level groups with five repetitions each, for 33,600 measured calls. Every group produced matching output arrays. Each filter family occupied each order position 35 times per condition.

## Pilot results

Across the 30 filter and condition pairs, all three criteria selected the same ID in 19 cases. Two different IDs were selected in eight cases and three different IDs in three cases. The latter occurred for the bilateral filter at salt-and-pepper densities of 1%, 5% and 20%. The following means give equal weight to the 30 pairs. They describe changes relative to each filter's own baseline.

| Criterion | Mean PSNR gain (dB) | Mean SSIM gain | Both means higher | Same as baseline | One mean lower | On a grid boundary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PSNR-optimal | +1.5669 | +0.04830 | 18 | 9 | 3 | 22 |
| SSIM-optimal | +1.3973 | +0.05385 | 19 | 10 | 1 | 24 |
| Balanced | +1.5016 | +0.05332 | 20 | 10 | 0 | 23 |

The two tables below report the individual PSNR and SSIM winners with their respective scores. The remaining columns describe the Balanced choice. Gaussian settings give kernel width / common σ. Median settings give kernel width. Bilateral settings give diameter / color σ / spatial σ. Gains use the same filter's baseline. Times are medians of the 105 image medians from the same serial session. Values are rounded only for display.

### Gaussian noise

| Level | Filter | PSNR winner, dB | SSIM winner | Balanced ID and settings | Balanced PSNR, dB | Balanced SSIM | Gain, dB | SSIM gain | Time, ms (base to Balanced) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | Gaussian | G001 34.744 | G001 0.9316 | G001 (3 / 0.5) | 34.744 | 0.9316 | +5.127 | +0.0803 | 0.1048 to 0.0730 |
| 5 | Median | M001 30.630 | M001 0.8583 | M001 (3) | 30.630 | 0.8583 | 0 | 0 | 0.0418 to 0.0418 |
| 5 | Bilateral | B086 37.841 | B089 0.9602 | B089 (9 / 25 / 1) | 37.804 | 0.9602 | +2.424 | +0.0282 | 0.3346 to 1.2372 |
| 10 | Gaussian | G001 30.767 | G002 0.8574 | G002 (3 / 0.8) | 30.459 | 0.8574 | +1.405 | +0.0296 | 0.1062 to 0.0747 |
| 10 | Median | M001 29.269 | M001 0.8059 | M001 (3) | 29.269 | 0.8059 | 0 | 0 | 0.0435 to 0.0435 |
| 10 | Bilateral | B093 33.440 | B093 0.9034 | B093 (9 / 50 / 1) | 33.440 | 0.9034 | +0.098 | +0.0009 | 0.3463 to 1.2709 |
| 20 | Gaussian | G008 27.775 | G009 0.7541 | G009 (5 / 1) | 27.570 | 0.7541 | 0 | 0 | 0.1062 to 0.1062 |
| 20 | Median | M001 26.639 | M001 0.6763 | M001 (3) | 26.639 | 0.6763 | 0 | 0 | 0.0435 to 0.0435 |
| 20 | Bilateral | B098 29.474 | B098 0.8007 | B098 (9 / 75 / 3) | 29.474 | 0.8007 | +2.297 | +0.1054 | 0.3454 to 1.2722 |
| 30 | Gaussian | G015 26.037 | G015 0.6725 | G015 (7 / 1) | 26.037 | 0.6725 | +0.009 | +0.0020 | 0.1065 to 0.2073 |
| 30 | Median | M002 24.811 | M002 0.5883 | M002 (5) | 24.811 | 0.5883 | +0.377 | +0.0289 | 0.0425 to 0.6873 |
| 30 | Bilateral | B078 27.145 | B106 0.7140 | B078 (7 / 150 / 3) | 27.145 | 0.7129 | +5.559 | +0.2697 | 0.3443 to 0.7274 |
| 50 | Gaussian | G022 23.975 | G022 0.5856 | G022 (9 / 1.5) | 23.975 | 0.5856 | +0.624 | +0.0593 | 0.1027 to 0.2498 |
| 50 | Median | M003 22.919 | M003 0.4783 | M003 (7) | 22.919 | 0.4783 | +1.871 | +0.0843 | 0.0415 to 5.5843 |
| 50 | Bilateral | B110 24.305 | B110 0.5662 | B110 (9 / 200 / 3) | 24.305 | 0.5662 | +8.787 | +0.3467 | 0.3277 to 1.2168 |

### Salt-and-pepper noise

| Level | Filter | PSNR winner, dB | SSIM winner | Balanced ID and settings | Balanced PSNR, dB | Balanced SSIM | Gain, dB | SSIM gain | Time, ms (base to Balanced) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1% | Gaussian | G002 29.349 | G001 0.8495 | G002 (3 / 0.8) | 29.349 | 0.8452 | +0.870 | +0.0319 | 0.1014 to 0.0716 |
| 1% | Median | M001 31.357 | M001 0.8816 | M001 (3) | 31.357 | 0.8816 | 0 | 0 | 0.0423 to 0.0423 |
| 1% | Bilateral | B056 26.585 | B001 0.8034 | B028 (3 / 200 / 10) | 26.355 | 0.7957 | +1.324 | +0.0386 | 0.3304 to 0.2174 |
| 3% | Gaussian | G009 26.819 | G009 0.7358 | G009 (5 / 1) | 26.819 | 0.7358 | 0 | 0 | 0.1035 to 0.1035 |
| 3% | Median | M001 31.108 | M001 0.8788 | M001 (3) | 31.108 | 0.8788 | 0 | 0 | 0.0424 to 0.0424 |
| 3% | Bilateral | B112 23.872 | B056 0.6118 | B056 (5 / 200 / 10) | 23.309 | 0.6118 | +2.798 | +0.0861 | 0.3360 to 0.3416 |
| 5% | Gaussian | G015 25.663 | G015 0.6750 | G015 (7 / 1) | 25.663 | 0.6750 | +0.011 | +0.0011 | 0.1067 to 0.2088 |
| 5% | Median | M001 30.861 | M001 0.8758 | M001 (3) | 30.861 | 0.8758 | 0 | 0 | 0.0437 to 0.0437 |
| 5% | Bilateral | B112 22.246 | B056 0.5054 | B084 (7 / 200 / 10) | 22.046 | 0.5035 | +3.708 | +0.1092 | 0.3455 to 0.7472 |
| 10% | Gaussian | G016 23.949 | G022 0.5992 | G022 (9 / 1.5) | 23.936 | 0.5992 | +0.345 | +0.0382 | 0.1047 to 0.2577 |
| 10% | Median | M001 29.978 | M001 0.8659 | M001 (3) | 29.978 | 0.8659 | 0 | 0 | 0.0425 to 0.0425 |
| 10% | Bilateral | B112 19.203 | B084 0.3455 | B084 (7 / 200 / 10) | 18.961 | 0.3455 | +3.597 | +0.1073 | 0.3449 to 0.7411 |
| 20% | Gaussian | G023 21.942 | G023 0.5199 | G023 (9 / 2) | 21.942 | 0.5199 | +0.991 | +0.0972 | 0.1035 to 0.2512 |
| 20% | Median | M001 26.780 | M001 0.8177 | M001 (3) | 26.780 | 0.8177 | 0 | 0 | 0.0426 to 0.0426 |
| 20% | Bilateral | B112 15.365 | B056 0.1857 | B084 (7 / 200 / 10) | 15.204 | 0.1849 | +2.827 | +0.0549 | 0.3454 to 0.7343 |

### Quality and time trade-offs

- At Gaussian noise σ = 50, the bilateral choice B110 increased mean PSNR by 8.787 dB and mean SSIM by 0.3467. The median call time increased from 0.3277 to 1.2168 ms. For this condition the Gaussian filter G022 had a lower mean PSNR of 23.975 dB and a higher mean SSIM of 0.5856 than B110 at 24.305 dB and 0.5662.
- For salt-and-pepper noise, the 3 × 3 median filter M001 won all three criteria at every density. It already served as the baseline. Its unchanged settings had the highest mean PSNR and mean SSIM among the three Balanced filters at each of these five levels.
- Four Balanced settings were faster than their baselines, 16 were slower and ten reused the baseline. The largest increase was 5.5428 ms for the median change from 3 × 3 to 7 × 7 at Gaussian noise σ = 50. At 1% salt-and-pepper noise, B028 reduced the median duration by 0.1130 ms, the largest decrease.
- The bilateral color σ curves in Figure 05 vary with noise intensity. For Gaussian noise σ = 5, small color σ values produced the largest marginal PSNR. At noise σ = 50 the marginal PSNR rose toward the upper end of the grid. Figures 06 and 07 show why a single spatial σ or diameter cannot summarize every condition.

### Losses relative to the two references

The PSNR-optimal choice lowered mean SSIM relative to the baseline for the Gaussian filter at Gaussian noise σ = 10 (G001, −0.004694) and σ = 20 (G008, −0.008568), and for the bilateral filter at 1% salt-and-pepper noise (B056, −0.000703). The SSIM-optimal Gaussian filter at 1% salt-and-pepper noise (G001) lost 0.015952 dB relative to its baseline.

Balanced had no group-level mean PSNR or SSIM loss against the baseline. Mean MSE still increased for four pairs. Under Gaussian noise σ = 30 it increased by 0.919 for G015 and 16.822 for M002. At salt-and-pepper densities of 5% and 10% it increased by 0.758 for G015 and 6.093 for G022 respectively.

Only two filter and condition pairs had a lower mean score than the unfiltered noisy input under any selection rule.

| Noise and filter | Criterion | ID | PSNR change from noisy (dB) | SSIM change from noisy |
| --- | --- | --- | ---: | ---: |
| Gaussian σ = 5, median | All three | M001 | −3.526885 | −0.035065 |
| Salt-and-pepper 1%, bilateral | PSNR | B056 | +1.193915 | −0.054673 |
| Salt-and-pepper 1%, bilateral | SSIM | B001 | −0.033847 | −0.007685 |
| Salt-and-pepper 1%, bilateral | Balanced | B028 | +0.963623 | −0.015403 |

Averages can hide losses on individual images. Of 3,150 Balanced image-level comparisons against the corresponding baseline, 1,632 improved both scores, 1,050 were unchanged and 468 lost at least one score. Among the 468 losses, 218 lost both scores and 250 had opposite changes. Relative to the noisy image, 2,719 improved both scores, 134 lost both and 297 moved in opposite directions.

### Search boundaries

Of the 90 selection records, 69 reached at least one lower or upper endpoint. Repeated selections of an ID count once per criterion and condition. Among the 30 Balanced choices, six Gaussian, eight median and nine bilateral choices reached an endpoint.

| Filter | Selected IDs on a boundary across the three rules | Active endpoints |
| --- | --- | --- |
| Gaussian | G001, G002, G022, G023 | Width 3 or 9. G001 also uses σ = 0.5. |
| Median | M001 | Width 3. |
| Bilateral | B001, B028, B056, B084, B112 | B001 uses all minima. The other four use color σ = 200 and spatial σ = 10. B028 and B112 also reach the minimum and maximum diameter respectively. |
| Bilateral | B086, B089, B093, B098, B106, B110 | Diameter 9. B086 uses color σ = 15, B089 and B093 use spatial σ = 1, and B110 uses color σ = 200. |

## Limitations and independent evaluation strategy

All choices are based on 105 pilot images. The scores come from the same images used to select the settings. This can overstate the benefit of tuning, especially when many candidates compete for a small lead. The grid sizes differ across families. A small numerical advantage or a boundary selection does not establish a statistically reliable advantage or a continuous optimum. One deterministic realization per image and condition leaves the sensitivity to alternative noise draws unmeasured. A change in average PSNR can differ in direction from a change in average MSE because PSNR takes a logarithm per image.

The experiment supplies both noise type and intensity. Actual sensor noise may have a different distribution or be unknown. No automatic noise identification was performed. Durations depend on the recorded machine and software. They exclude image loading, noise generation, quality scoring and plotting.

The [parameter export](../config/optimized_parameters_v1.json) freezes all three choices per filter and known condition. A future independent study should keep this file and the original baseline settings fixed, apply the same noise and measurement protocol to the 1,994 reserved images and report paired changes against both references. Report all preselected rules separately. Changing a setting after observing independent scores would require a new validation design. No independent image was opened or scored in Stage 7.
