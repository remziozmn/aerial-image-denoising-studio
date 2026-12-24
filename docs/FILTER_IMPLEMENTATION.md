# Noise reduction filters

Stage 4 integrates three OpenCV filters into the existing RGB pipeline. It verifies that each method receives the same noisy input and returns a valid image. The pilot produced 3,150 outputs from 1,050 inputs. All structural checks passed. These checks do not establish an improvement in image quality.

## Introduction to image denoising

Denoising estimates the underlying image from a corrupted observation. Local smoothing can reduce visible fluctuations while also changing edges and texture. This stage studies that trade-off visually under fixed baseline settings. The mathematical descriptions below explain the general behavior of each method. OpenCV performs the filtering.

## Baseline parameter selection

The [configuration](../config/experiment_config.json) records the prescribed initial parameters. They stay fixed across both noise types, every noise level and every class. No parameter search or selection by measured performance took place.

| Method | OpenCV function | Baseline | Border handling |
| --- | --- | --- | --- |
| Gaussian | `cv2.GaussianBlur` | 5 × 5 kernel, σx = 1.0 px, σy = 1.0 px | Explicit `cv2.BORDER_REPLICATE` |
| Median | `cv2.medianBlur` | 3 × 3 window | Internal replicated borders |
| Bilateral | `cv2.bilateralFilter` | Diameter 5 px, σcolor = 50.0, σspace = 3.0 px | Explicit `cv2.BORDER_REPLICATE` |

Kernel sizes and diameters must be odd integers of at least three. Filter standard deviations must be finite and strictly positive. The functions reject invalid input with `ValueError`. The Gaussian **noise** standard deviation is expressed in intensity units. The Gaussian **filter** standard deviations control spatial distance in pixels.

## Mathematical models and theoretical expectations

Let \(Y(p)\) denote the noisy RGB vector at pixel \(p\), and let \(Y_c(p)\) denote its component in channel \(c\). Each filter estimates its output from \(Y\) directly.

### Gaussian filter

For a square \(k\times k\) kernel with radius \(a=(k-1)/2\), let \(u\) and \(v\) be horizontal and vertical offsets. The discrete Gaussian weights are normalized over the finite kernel.

$$
g(u,v)=\exp\!\left[-\frac{1}{2}
\left(\frac{u^2}{\sigma_x^2}+\frac{v^2}{\sigma_y^2}\right)\right],
\qquad
G(u,v)=\frac{g(u,v)}
{\sum_{i=-a}^{a}\sum_{j=-a}^{a}g(i,j)}.
$$

$$
\widehat X_c(p)=\sum_{u=-a}^{a}\sum_{v=-a}^{a} G(u,v)\,Y_c(p+(u,v)).
$$

The same spatial weights apply independently to each channel. Averaging nearby samples can reduce high-frequency variation. It can also soften narrow markings and mix colors across a boundary.

### Median filter and order statistics

Let \(n=k^2\) and sort the neighborhood values of one channel in ascending order. The median is the central order statistic.

$$
y_{c,(1)}\leq y_{c,(2)}\leq\cdots\leq y_{c,(n)},\qquad
\widehat X_c(p)=y_{c,((n+1)/2)}.
$$

The 3 × 3 baseline selects the fifth of nine values for each channel. Isolated extreme values have limited influence on the central rank. Thin features may also be removed if they occupy only a few samples in the window. OpenCV computes each channel median independently, so the three selected values can originate at different spatial positions.

### Bilateral filter

Bilateral weighting combines spatial proximity and color similarity. Let \(\Omega_d(p)\) be the neighborhood controlled by diameter \(d\). Write \(\Delta(Y(p),Y(q))\) for the color difference used by the implementation. The following normalized model describes the two weight factors. [Tomasi and Manduchi, Bilateral Filtering for Gray and Color Images](https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/MANDUCHI1/Bilateral_Filtering.html)

$$
w_s(p,q)=\exp\!\left(-\frac{\lVert p-q\rVert_2^2}{2\sigma_{\mathrm{space}}^2}\right),
\qquad
w_r(p,q)=\exp\!\left(-\frac{\Delta(Y(p),Y(q))^2}{2\sigma_{\mathrm{color}}^2}\right).
$$

$$
\widehat X(p)=
\frac{\sum_{q\in\Omega_d(p)} w_s(p,q)\,w_r(p,q)\,Y(q)}
{\sum_{q\in\Omega_d(p)} w_s(p,q)\,w_r(p,q)}.
$$

Spatial weighting limits the influence of distant pixels. Range weighting reduces the contribution of dissimilar colors. This can limit averaging across an edge. It can also leave an isolated impulse visible if the corrupted center differs strongly from its neighbors. The wrapper supplies all three channels in a single call and delegates the numerical details to OpenCV.

## RGB image handling and border handling

The existing reader supplies RGB arrays. Every filter accepts a nonempty \(H\times W\times3\) `uint8` input. The filters preserve channel order and image dimensions. All operations occur in the original RGB coordinates without grayscale conversion, resizing or channel reordering.

Replicated borders extend the nearest valid edge pixel outside the image. Gaussian and bilateral calls request replication explicitly. The installed OpenCV `medianBlur` uses it internally. These behaviors were checked against the installed OpenCV 5.1.0 function documentation and direct calls using the same settings. Each complete image is filtered before any detail is cropped for display.

## Fair comparison methodology

The runner reads the three manifests and the existing inventory without changing them. It checks the 105 pilot entries against the stored pilot flags, five images per class, and checks ID separation from the 1,994 evaluation entries and one excluded entry. Only images referenced by the pilot manifest are opened.

The [Stage 3 noise settings](NOISE_GENERATION.md) are reused with base seed 42 and repetition index 0. Each pilot image receives Gaussian noise at standard deviations 5, 10, 20, 30 and 50 and salt-and-pepper noise at densities 1%, 3%, 5%, 10% and 20%.

1. Read one original and preserve a copy for comparison.
2. Call `generate_noisy_image` once per image, noise type and level.
3. Compare the deterministic seed and SHA-256 of the noisy RGB bytes with that condition's Stage 3 CSV record. A mismatch stops the run.
4. Pass a single read-only view of the noisy array to all three functions through `apply_all_filters`. Each filter reads that same source and returns separate output storage.
5. Verify the outputs and compare the original and noisy arrays with their snapshots. Record the three results under the same condition and input digest.
6. Retain only the 18 image–condition combinations needed to render the figures. Accumulate the other measurements as table rows.

The public functions in [filters.py](../src/filters.py) are `apply_gaussian_filter`, `apply_median_filter`, `apply_bilateral_filter`, `apply_filter` and `apply_all_filters`. For a single method, pass the corresponding parameter dictionary to `apply_filter`. For all methods, pass the complete `config["filters"]` dictionary to `apply_all_filters`.

## Experimental workflow and output validation

Run the following command from the project root after the Stage 3 records are available.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\run_filter_analysis.py
```

The [validation CSV](../results/metrics/filter_validation.csv) contains one row per filtered output. It records the image, noise condition, exact seed, repetition, noisy input digest, filter settings and output checks. Read seeds as text or unsigned 64-bit integers. Minimum, maximum, mean and population standard deviation describe all output RGB channel values together. No reference-based quality score is calculated.

An output must be nonempty, have the original shape, retain three channels and `uint8` storage, stay in the 0–255 range and use storage independent of the inputs. The two input snapshots must also match. The [summary](../results/metrics/filter_summary.json) records parameters, counts, validation failures, the OpenCV version and a per-figure list of image IDs, conditions and crop coordinates.

| Filter | Gaussian noise | Salt-and-pepper noise | Total |
| --- | ---: | ---: | ---: |
| Gaussian | 525 | 525 | 1,050 |
| Median | 525 | 525 | 1,050 |
| Bilateral | 525 | 525 | 1,050 |
| Total | 1,575 | 1,575 | 3,150 |

All 1,050 noisy inputs matched their Stage 3 records. All 3,150 outputs passed validation. The 253 × 256 pilot image `mobilehomepark24.tif` retained that size through all 30 outputs. File hashes of the pilot originals and previous results were unchanged after the analysis.

## Figures and actual visual observations

The ten comparison figures generated under `results/figures/filters/` use the column order Original, Noisy, Gaussian Filter, Median Filter and Bilateral Filter. Each caption reports the fixed settings. The following observations come from inspection of these figures.

| Figures | Inputs and conditions | Observed details |
| --- | --- | --- |
| 01–02 | `airplane19.tif` at all five levels of each noise type | At Gaussian noise σ = 50, colored speckles remain visible in the bilateral panel. At 20% impulse density, isolated dark and bright dots remain visible on the pavement in the median panel. |
| 03–04 | Airplane, forest, beach, harbor and chaparral at σ = 20 or 5% density | Fine tree and surf patterns look smoother in the Gaussian panels. In the 5% impulse comparison the median panels show fewer isolated black and white speckles than the noisy inputs. |
| 05–06 | `harbor44.tif`, 64 × 64 crop at (22, 90) from Stage 3 | Small gaps between boats and the dock appear softer in the Gaussian panel. White and black impulse pixels remain visible in the bilateral panel. |
| 07–08 | Airplane residuals at σ = 20 or 5% density | The Gaussian residual map shows the outline of the wings and pavement markings. The bilateral impulse residual shows scattered bright points. |
| 09 | `harbor44.tif`, 80 × 80 crop at (151, 13) | The boundary between the pier and the water varies in sharpness across panels. The Gaussian panel spreads the narrow pier outlines across adjacent pixels. |
| 10 | `forest20.tif`, 80 × 80 crop at (90, 42) | Small canopy features merge into smoother patches in the Gaussian panel. Fine speckling is visible in the bilateral result under Gaussian noise. |

Crop coordinates use zero-based \((x,y)\) from the upper-left corner. All crops use nearest-neighbor display. Figures 09 and 10 show the Gaussian σ = 20 row followed by the 5% salt-and-pepper row. The five class examples and the 64 × 64 crop were taken from the Stage 3 summary.

For an original \(X\) and any noisy or filtered RGB panel \(A\), each residual map displays

$$
R_A(p)=\frac{1}{3}\sum_{c\in\{R,G,B\}}|X_c(p)-A_c(p)|.
$$

The arrays are converted to signed 16-bit integers before subtraction. All four maps in each figure use the same 0–255 range, square-root color mapping and shared colorbar. The square root changes the display only. A visible outline can reflect smoothing of genuine detail as well as noise remaining in a panel.

## Limitations

These results apply to one repetition and one parameter set per filter. The selected crops are illustrative. Structural validation and visual inspection do not establish a performance ranking. Stage 4 includes no PSNR, SSIM, quantitative edge preservation, filter timing comparisons or optimization. The evaluation images remain reserved for later work.
