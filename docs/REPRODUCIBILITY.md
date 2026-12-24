# Reproducing the study

The supplied results are an archive of the completed study. The locally prepared 42-image demonstration library is only for the interface. Reproduction requires all original TIFF files and a fresh output location.

## Dataset preparation

Follow the [acquisition and integrity instructions](../data/README.md). Keep the original names under `data/raw/UCMerced_LandUse/Images/<class>/` in the new workspace. The scanner assigns stable IDs from class-relative paths, reads RGB data at native resolution and records a complete inventory. The [study configuration](../config/experiment_config.json) defines the paths and defaults.

## Pilot and evaluation split

The inventory contains 2,100 readable files in 21 classes. Sorted classes and candidate paths, a local `random.Random(42)` and sampling without replacement give five pilot images per class. Compare the regenerated identifiers with the [pilot](../data/samples/pilot_samples.csv), [evaluation](../data/samples/evaluation_samples.csv) and [excluded](../data/samples/excluded_samples.csv) lists.

### Duplicate image handling

The dataset scan groups identical decoded arrays by shape, type and pixel bytes. Both `airplane01.tif` and `airplane02.tif` remain in the inventory. Neither was eligible for the pilot. The first is in evaluation and the second is excluded. The 105 pilot images and 1,994 independent evaluation images have no pixel-identical overlap. Evaluation has 94 airplane images and 95 per remaining class.

## Random seed management

[Noise generation](../src/noise.py) serializes the base seed 42, image ID, noise type, numeric level and repetition index 0 as a compact JSON array. The first eight bytes of its SHA-256 digest, interpreted as a big-endian integer, seed NumPy's generator. The filter name never enters the seed. Reuse one noisy image for every method at that condition.

## Noise generation settings

- Gaussian noise adds independent zero-mean samples to RGB components with σ in {5, 10, 20, 30, 50}. Clip to [0, 255] and round before conversion to unsigned 8-bit values.
- Salt-and-pepper noise selects spatial positions without replacement at densities {0.01, 0.03, 0.05, 0.10, 0.20}. With a salt fraction of 0.5, each position becomes white or black in all channels.

## Filter parameters

| OpenCV filter | Baseline | Pilot search |
| --- | --- | --- |
| Gaussian | 5 × 5, σx = σy = 1 | Width 3, 5, 7, 9 × shared σ 0.5, 0.8, 1, 1.5, 2, 2.5 |
| Median | 3 × 3 | Width 3, 5, 7, 9 |
| Bilateral | Diameter 5, color σ 50, spatial σ 3 | Diameter 3, 5, 7, 9 × color σ 15, 25, 50, 75, 100, 150, 200 × spatial σ 1, 3, 5, 10 |

## Optimization procedure

Evaluate the [140 grid settings](../config/optimization_config.json) on 105 pilot images and ten conditions. For each filter and condition, maximize mean PSNR, maximize mean SSIM and minimize the average of their descending ranks. Equal values share mean ranks. Balanced ties favor higher SSIM, then higher PSNR, smaller neighborhoods and ascending parameter IDs. Freeze all [90 choices](../config/optimized_parameters_v1.json) before evaluation. See the [selection rules](PARAMETER_OPTIMIZATION.md).

## Evaluation procedure

On 1,994 distinct held-out images, use the ten known conditions with the same generator. Score the noisy input and each filter's baseline and three frozen settings. Reuse identical configurations. This yields 19,940 noisy inputs and 127,616 distinct filtered cases. Repeated method labels and timing calls do not increase the sample size. For noise-family summaries, average the five levels within each image first.

## Quality metrics

Use the clean RGB reference. Compute full-array MSE and PSNR with a peak of 255. SSIM averages channels with an 11 × 11 Gaussian window, σ = 1.5, population covariance and range 255. PSNR and SSIM gains subtract the corresponding noisy score. See [metric definitions](QUALITY_METRICS.md).

## Processing time measurement

Use one OpenCV thread with OpenCL disabled. Warm up each configuration three times. Use `time.perf_counter_ns()` around only the filter call and take the median of five repetitions. Keep image loading, noise generation and scoring outside the timer. Run timing separately from parallel quality measurement. Compare against the [recorded environment](../results/evaluation/independent_evaluation_v1/metrics/benchmark_environment.json). Timings depend on system load and hardware.

## Statistical analysis

Pair Balanced results by image within each condition and metric. Report pointwise 95% Student t intervals for means. Apply Friedman tests with Kendall's W, followed by two-sided Wilcoxon signed-rank comparisons for significant tests at α = 0.05. Apply Holm adjustment separately to each group of three pairs. Treat Spearman feature correlations as descriptive.

For the edge subset, take the ten lowest `noise_seed(42, image_id, "edge_sample", 0)` keys per class. At Gaussian σ = 20 and 5% salt-and-pepper noise, compare 3 × 3 grayscale Sobel magnitude maps with the clean reference using Pearson correlation and mean absolute error. See the [analysis notes](FINAL_ANALYSIS.md).

## Experiment execution order

Start in the extracted application directory after installation. In Windows Command Prompt, activate its environment and prepare a **new** sibling folder. The helper only copies source files and starting configurations.

```bat
call .venv\Scripts\activate.bat
python scripts/prepare_reproduction.py ../AerialStudy
cd ../AerialStudy
```

Place the complete dataset in this new folder as described above. Confirm that `data/raw/UCMerced_LandUse/Images/airplane/airplane00.tif` exists. Run these commands in order, waiting for each to finish successfully.

```bat
python run_dataset_analysis.py
python run_noise_analysis.py
python run_filter_analysis.py
python run_metrics_validation.py
python run_pilot_experiments.py
python run_parameter_optimization.py
python run_independent_evaluation.py
python run_class_analysis.py
python run_final_analysis.py
```

Use the new workspace for every step. Later scripts consume intermediate rows, checkpoints and figures produced earlier. The compact application archive retains summaries and selected figures. Compare regenerated results with the original [evaluation summaries](../results/evaluation/independent_evaluation_v1/metrics/) and [final analysis](../results/final_analysis/).

## Compact and complete records

The distribution includes the study summaries, source configurations and a checksum manifest. The two summary tests in the README check recorded counts, selection rules, hashes and consistency with the frozen parameters. Omitted images and large raw CSVs remain listed in the original study metadata for provenance.

The full integration tests `test_real_optimization_tables` and `test_real_evaluation` use the raw results. They skip only when all required raw files for the corresponding study are absent in an explicitly marked compact release. A partial set fails. A missing or changed published summary also fails.

To validate a fresh full run, copy the distribution's `tests/` directory into the completed study workspace. Do not copy the compact manifest. Run the following in that workspace with the same environment active.

```bat
python -m pytest -q tests/test_optimization.py::test_real_optimization_tables tests/test_evaluation.py::test_real_evaluation
```

Use the complete, internally consistent outputs of that single run. Timing values are environment dependent. Avoid mixing new runs and archived summaries.
