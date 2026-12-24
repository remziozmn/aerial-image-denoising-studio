# Noise generation and validation

Stage 3 applies two noise models at five levels each to 105 pilot images from the UC Merced Land Use Dataset. The recorded run used 1,050 distinct image–condition combinations and repetition index 0. It measures the noise delivered to the image and the effects of storing the result as 8-bit RGB.

## Pilot and evaluation split

The full [dataset inventory](../results/metrics/dataset_inventory.csv) retains 2,100 files. The runner reads each original, compares its metadata with the inventory and hashes its decoded pixel array together with the array shape and data type. It checks class counts, the duplicate group, pilot balance and partition membership before generating noise.

| Manifest | Images | Purpose |
| --- | ---: | --- |
| [Pilot](../data/samples/pilot_samples.csv) | 105 | Five images per class for development and noise validation |
| [Evaluation](../data/samples/evaluation_samples.csv) | 1,994 | Held out from noise generation in this stage |
| [Excluded](../data/samples/excluded_samples.csv) | 1 | Duplicate retained in the source data |

The three lists cover the inventory exactly once. The pilot and evaluation lists share zero IDs and zero decoded pixel arrays. The evaluation list contains 94 airplane images and 95 images from each of the other 20 classes. Only the pilot enters the noise loop. Of the 105 pilot images, 104 measure 256 × 256 pixels and `mobilehomepark24.tif` measures 253 × 256 pixels. All keep their original dimensions.

### Duplicate handling

`airplane01.tif` and `airplane02.tif` have identical decoded pixels. The first sorted path, `airplane01.tif` (`ucm_bfe67416c85bde7c5249`), is the retained evaluation image. The excluded row for `airplane02.tif` (`ucm_87ea6071cc1f554b414e`) records `duplicate_pixels` and the retained ID. Neither was in the original pilot. Its 105 selections remain unchanged.

The Stage 2 runner now creates all three manifests. Pilot selection excludes entire duplicate groups. When repairing a pilot that contains an excluded copy, the split function substitutes the first eligible unused path in the same class after sorting. The check rejects overlapping IDs, incomplete coverage and any repeated content in the active sets.

## Gaussian noise mathematical model

Let \(X_{ijc}\) be an unsigned 8-bit RGB intensity at row \(i\), column \(j\) and channel \(c\). Independent samples are drawn for every spatial position and channel.

$$
Z_{ijc}\sim\mathcal{N}(\mu,\sigma^2),\qquad
V_{ijc}=\operatorname{float32}(X_{ijc})+Z_{ijc}.
$$

The stored output and the measured residual are

$$
Y_{ijc}=\operatorname{uint8}\!\left(\operatorname{rint}
\left(\min(255,\max(0,V_{ijc}))\right)\right),
\qquad
D_{ijc}=\operatorname{float32}(Y_{ijc})-\operatorname{float32}(X_{ijc}).
$$

### Gaussian noise parameters and numerical precision

The [configuration](../config/experiment_config.json) sets \(\mu=0\) and \(\sigma\in\{5,10,20,30,50\}\) in intensity units on the 0–255 scale. NumPy `Generator.normal` draws the full \(H\times W\times 3\) array. Both the input and the applied noise use `float32` before addition. Summaries accumulate in `float64`. Zero mean and zero sigma reproduce the original values. Negative sigma raises `ValueError`.

### Clipping and quantization

The code counts strict excursions below zero or above 255 before clipping. An exact endpoint alone does not count as clipping. With \(N=3HW\) channel values, the rates are

$$
p_{\mathrm{low}}=\frac{1}{N}\sum_{ijc}\mathbf{1}[V_{ijc}<0],
\qquad
p_{\mathrm{high}}=\frac{1}{N}\sum_{ijc}\mathbf{1}[V_{ijc}>255].
$$

After clipping, `np.rint` rounds to the nearest integer with ties to even. Clipping truncates large changes near the endpoints. Rounding adds a quantization effect. The measured final residual includes both effects, so its standard deviation can differ from the requested Gaussian sigma.

## Salt-and-pepper noise mathematical model

### Noise density and salt-to-pepper ratio

Let \(P=HW\) count spatial pixels. The density \(d\) is the fraction selected for replacement. The salt ratio \(r\) is the fraction of selected pixels assigned white. The run used \(d\in\{0.01,0.03,0.05,0.10,0.20\}\) and \(r=0.5\). The generator requires both values in \([0,1]\).

$$
K=\operatorname{round}(Pd),\qquad
K_s=\operatorname{round}(Kr),\qquad K_p=K-K_s.
$$

Python `round` uses ties to even. The per-image count is exact after rounding. When \(K\) is odd, the white and black counts differ by one. The 50% setting targets a 1:1 ratio.

### RGB channel handling

NumPy `Generator.choice` draws \(K\) distinct positions without replacement and returns them in random order. The first \(K_s\) form set \(S\), and the remaining \(K_p\) form set \(B\). A single assignment changes all three channels together on an image copy.

$$
Y_{ij}=
\begin{cases}
(255,255,255), & (i,j)\in S,\\
(0,0,0), & (i,j)\in B,\\
X_{ij}, & \text{otherwise}.
\end{cases}
$$

A selected white pixel assigned white or a selected black pixel assigned black stays unchanged. Selection and visible change therefore have separate measurements.

$$
\widehat d_{\mathrm{selected}}=\frac{K}{P},
\qquad
\widehat d_{\mathrm{changed}}=\frac{1}{P}
\sum_{ij}\mathbf{1}[\exists c\,:\,Y_{ijc}\ne X_{ijc}].
$$

## Random seed management and experimental reproducibility

For each condition, `noise_seed` encodes the ordered list `[base_seed, image_id, noise_type, noise_level, repetition_index]` as compact UTF-8 JSON. It casts the level to a float, so numerically identical integer and floating-point levels share a seed. The first eight SHA-256 digest bytes form an unsigned big-endian integer. Each call constructs its own `np.random.default_rng(seed)`. The base seed is 42 and the default repetition index is 0.

The condition is independent of iteration order and Python's randomized hash function. Changing the image, noise type, level, repetition or base seed gives a separate stream in the tested conditions. The CSV stores the exact seed and a SHA-256 digest of the final RGB bytes. Read seed columns as text or unsigned 64-bit integers to avoid floating-point precision loss.

For a later comparison, call `generate_noisy_image(image, image_id, noise_type, noise_level, config, repetition_index=0)` once and supply the same returned array to each method. The analysis uses `return_details=True` to retrieve measurements and the original Gaussian draw from that same call. Only measurements, histogram counts and the examples needed for the figures are retained. No individual noisy files are written.

## Noise validation methodology

### Gaussian checks

For each image and level the code measures the mean and population standard deviation of the applied `float32` samples before clipping, then computes the same statistics on the signed final residual. For a Gaussian sample of size \(N\), the checks use six standard errors of the mean and approximately six standard errors of the standard deviation.

$$
|\bar Z-\mu|\leq \frac{6\sigma}{\sqrt N},
\qquad
|s_Z-\sigma|\leq \frac{6\sigma}{\sqrt{2(N-1)}}.
$$

The factor six permits ordinary sampling variation across many checks while detecting substantial scaling or centering errors. This is a diagnostic for the first two moments. It is not a formal test of normality or a bound on the clipped residual. The same checks apply to the pooled raw samples.

For group \(i\) with count \(n_i\), mean \(m_i\) and population standard deviation \(s_i\), the pooled moments use both within-image and between-image variation.

$$
m=\frac{\sum_i n_i m_i}{\sum_i n_i},\qquad
s=\sqrt{\frac{\sum_i n_i\left[s_i^2+(m_i-m)^2\right]}{\sum_i n_i}}.
$$

Every level pooled 20,641,536 channel values. Histogram counts were accumulated from the applied draws in 160 bins spanning \(\mu\pm8\sigma\). The counts included all samples in this run. The figure shows the central \(\mu\pm4\sigma\) range. Counts are divided by sample count and bin width for comparison with the theoretical density from `scipy.stats.norm.pdf`.

### Impulse checks

Each application checks the requested rounded count, number of unique positions, actual white and black assignments, and equality of selected count with changed plus selected-but-unchanged count. Each density pools 6,880,512 spatial pixels. Pooled rates use sums of counts over images. Integer rounding takes place separately on each image.

## Actual experimental observations

All 525 Gaussian applications and 525 salt-and-pepper applications passed their respective checks. All 1,050 condition seeds were distinct. A separate Python session replayed the same conditions with a different `PYTHONHASHSEED`. Both validation CSVs, including the output digests, and the JSON summary were byte-identical. This replay is a reproducibility check on the same observations.

### Gaussian results

All means and standard deviations use intensity units. Lower and upper clipping percentages refer to RGB channel values.

| Target σ | Raw mean | Raw SD | Final mean | Final SD | Lower clip | Upper clip | Total clip |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.000921 | 5.000743 | 0.002955 | 4.997211 | 0.22163% | 0.17494% | 0.39656% |
| 10 | 0.001578 | 10.002571 | 0.005265 | 9.965418 | 0.35011% | 0.30307% | 0.65318% |
| 20 | -0.000348 | 19.996414 | 0.016568 | 19.802334 | 0.79605% | 0.63173% | 1.42778% |
| 30 | 0.000207 | 29.996165 | 0.070573 | 29.393612 | 1.61614% | 1.15485% | 2.77099% |
| 50 | 0.005005 | 50.003117 | 0.335416 | 47.169526 | 4.30686% | 3.10421% | 7.41107% |

At the highest level, 7.41107% of channel values exceeded the storage range before clipping. The raw standard deviation was 50.003117. The final residual standard deviation fell to 47.169526. Lower excursions were more frequent than upper excursions at every tested level.

### Salt-and-pepper results

| Target | Selected | Salt | Pepper | Changed | Selected unchanged | Selected rate | Changed rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 68,768 | 34,436 | 34,332 | 68,737 | 31 | 0.999461% | 0.999010% |
| 3% | 206,407 | 103,204 | 103,203 | 206,286 | 121 | 2.999878% | 2.998120% |
| 5% | 344,046 | 171,971 | 172,075 | 343,845 | 201 | 5.000296% | 4.997375% |
| 10% | 688,093 | 344,046 | 344,047 | 687,701 | 392 | 10.000608% | 9.994910% |
| 20% | 1,376,082 | 688,093 | 687,989 | 1,375,262 | 820 | 19.999704% | 19.987786% |

At the 20% setting, 820 selected pixels already matched the assigned color. Across all five settings, 1,565 assignments left their selected pixel unchanged.

## Outputs and figures

- [Gaussian validation](../results/metrics/gaussian_noise_validation.csv) and [salt-and-pepper validation](../results/metrics/salt_pepper_noise_validation.csv) contain one row per condition.
- The [summary](../results/metrics/noise_summary.json) records level summaries, validation outcomes, the split, per-figure image IDs and zoom coordinates.
- The eight 300 DPI figures generated under `results/figures/noise/` show both level grids, five classes, raw histograms, two validation plots, difference maps and a common crop. The grids and maps use `airplane19.tif`. The five-class comparison adds `forest20.tif`, `beach03.tif`, `harbor44.tif` and `chaparral69.tif`.
- The comparison uses \(\sigma=20\) and \(d=0.05\). Difference maps use the mean of the three absolute signed-channel differences per pixel, with one shared square-root color scale from 0 to 255. The harbor crop uses zero-based columns 22–85 and rows 90–153, with nearest-neighbor display.

## Limitations

The measurements describe the pilot at one repetition index. Clipping depends on image brightness, and the changed impulse rate depends on pre-existing pure black and white pixels. The two models are controlled perturbations. These results do not establish how well they reproduce physical sensor noise or how any filter performs. Exact pixel equality cannot detect near-duplicates. Reproduction was verified using the project environment and pinned library versions.
