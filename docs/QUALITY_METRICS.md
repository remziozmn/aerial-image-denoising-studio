# Image quality metrics

Stage 5 checks the measurement procedure on five pilot images under two noise conditions. Each condition yields one noisy score set and three filtered score sets. The [40 records](../results/metrics/quality_metrics_validation.csv) come from ten noisy arrays. The [benchmark](BENCHMARK_METHODOLOGY.md) reuses one timed output per filter to compute quality.

## Full-reference assessment

Let \(X\) be the original decoded image, \(N\) the noisy image and \(F\) a filter output. Each comparison uses \(X\) as its first argument. The baseline score is \(Q(X,N)\). The other scores are \(Q(X,F)\) for the Gaussian, median and bilateral filters. The original is a reference for the added noise. It may already contain sensor or acquisition artifacts.

The functions in [metrics.py](../src/metrics.py) accept two nonempty, equally sized \(H\times W\times3\) RGB arrays of type `uint8`. Channel order comes from the [image reader](../src/dataset.py). No step resizes the arrays, converts them to grayscale or writes into their pixels. All channels use the fixed intensity range \(L=255\), including images with a narrower observed range.

`calculate_quality_metrics(reference, candidate, config["metrics"])` returns `mse`, `psnr_db` and `ssim` as Python floats. The configuration comes from [experiment_config.json](../config/experiment_config.json). Each metric is also available as a standalone function.

## Mean squared error

For candidate \(Y\), the squared error is averaged across all spatial samples and channels.

$$
\operatorname{MSE}(X,Y)=
\frac{1}{3HW}
\sum_{i=1}^{H}\sum_{j=1}^{W}\sum_{c=1}^{3}
(X_{ijc}-Y_{ijc})^2 .
$$

`calculate_mse` calls `skimage.metrics.mean_squared_error`. The library performs floating-point arithmetic before subtraction. This avoids unsigned wraparound when a dark reference pixel is paired with a brighter candidate. MSE has squared intensity units. Lower values indicate smaller pixel errors. A large error at a single pixel receives more weight than a small error.

## Peak signal-to-noise ratio

`calculate_psnr` uses `skimage.metrics.peak_signal_noise_ratio` with `data_range=255`. It uses one error estimate over the entire RGB array.

$$
\operatorname{PSNR}(X,Y)=
10\log_{10}\left(\frac{L^2}{\operatorname{MSE}(X,Y)}\right)
\quad\text{dB},\qquad \operatorname{MSE}>0 .
$$

When the arrays are identical, the function returns \(+\infty\) before evaluating the division. All other calls retain the normal warning policy. No finite cap replaces an infinite result.

For \(n\) images, each score contributes equally to the arithmetic mean.

$$
\overline{\operatorname{PSNR}}=
\frac{1}{n}\sum_{k=1}^{n}\operatorname{PSNR}(X_k,Y_k).
$$

The logarithm is applied before aggregation. Computing a single PSNR from the mean MSE would produce a different statistic. The same per-image weighting applies to MSE, SSIM and paired changes.

## Structural similarity index

SSIM combines local luminance, contrast and structural information. In the common combined form, \(x,y\) are corresponding windows in one channel. Their weighted means are \(\mu_x,\mu_y\), their variances are \(\sigma_x^2,\sigma_y^2\), and their covariance is \(\sigma_{xy}\). [Wang et al. (2004)](https://doi.org/10.1109/TIP.2003.819861)

$$
\operatorname{SSIM}(x,y)=
\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}
     {(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)},
\qquad
C_1=(K_1L)^2,\quad C_2=(K_2L)^2 .
$$

`calculate_ssim` calls `skimage.metrics.structural_similarity` once on the complete RGB pair. The library computes a spatial average for each channel and returns their arithmetic mean. Equal RGB channel weighting is a project choice. [scikit-image metric reference](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity)

$$
S_{\mathrm{RGB}}=\frac{S_R+S_G+S_B}{3}.
$$

| Setting | Value | Meaning |
| --- | --- | --- |
| `data_range` | 255 | Fixed 8-bit range |
| `channel_axis` | −1 | RGB components occupy the last axis |
| `gaussian_weights` | True | Samples near the center receive more weight |
| `sigma` | 1.5 px | Standard deviation of the Gaussian weights |
| `win_size` | 11 | 11 × 11 support at the chosen sigma, with both dimensions checked before the call |
| `use_sample_covariance` | False | Population normalization |
| `K1`, `K2` | 0.01, 0.03 | Stabilizing constants specified in the metric module |

The score is returned unchanged. Strong negative covariance can produce a negative score. A separate test uses inverted RGB samples to check that this behavior is preserved.

## Measuring improvement

`calculate_quality_improvement(noisy_metrics, filtered_metrics)` compares two sets of scores against the same original. Let subscripts \(N\) and \(F\) indicate the noisy and filtered candidates. Write \(P\) for PSNR, \(S\) for RGB SSIM and \(E\) for MSE.

$$
\Delta P=P_F-P_N,\qquad \Delta S=S_F-S_N,\qquad
R_E=E_N-E_F,\qquad R_{\%}=100\frac{R_E}{E_N}\quad(E_N>0).
$$

A positive value represents improvement in the corresponding measure. A negative value records deterioration. The noisy rows in the CSV have zero change by convention and empty timing fields. Improvement counts exclude those baseline rows.

| Case | Treatment |
| --- | --- |
| \(E_N=0\) | The percentage is undefined. The absolute difference remains valid. |
| \(P_N=P_F=+\infty\) | The change in PSNR is undefined. |
| Exactly one PSNR is infinite | The change keeps its mathematical sign, positive for a perfect filtered output and negative for a perfect noisy input. |
| Undefined change | The function returns `None` and the CSV field is blank. |
| Nonfinite or undefined group mean | The JSON value is `null` with a companion `_status` of `positive_infinity`, `negative_infinity` or `undefined`. The summary retains the full group when testing whether its mean is defined. |

The CSV keeps the calculated precision. The tables and figures round values only for display. Floating-point comparisons use tolerances. Both JSON writers reject unencoded nonfinite values.

## Mathematical validation

[Metric tests](../tests/test_metrics.py) exercise analytical cases, invalid inputs in both argument positions, unchanged inputs, signed changes and cross-checks. These small constructed inputs are separate from the pilot records.

| Input pair | Expected result verified |
| --- | --- |
| Identical RGB arrays | MSE \(0\), PSNR \(+\infty\), SSIM \(1\) |
| Solid black and white | MSE \(65025\), PSNR \(0\) dB, SSIM \(C_1/(255^2+C_1)=1/10001\) |
| All components 100 and 110 | MSE \(100\), PSNR \(28.1308036\) dB |
| A difference of 10 in a single channel | MSE \(100/3\), PSNR \(32.9020162\) dB for each choice of channel |
| Errors of 10 followed by 20 | PSNR change \(-6.0206\) dB and MSE reduction \(-300\%\) |
| Large differences in both directions | Symmetric MSE without 8-bit overflow |
| Different channel content | One RGB call matches the mean of three separate library SSIM calls |

The runner also compares each nonzero-error PSNR with `cv2.PSNR`. All 40 pilot comparisons passed the absolute tolerance of \(10^{-8}\) dB. The largest observed difference was \(7.11\times10^{-15}\) dB.

## Observations from the five images

The [summary](../results/metrics/quality_summary.json) describes `airplane19.tif`, `forest20.tif`, `beach03.tif`, `harbor44.tif` and `chaparral69.tif` at seed 42 and repetition 0. Each row below averages five per-image values. Changes are computed at full precision before rounding.

| Noise | Method | MSE | PSNR (dB) | RGB SSIM | ΔPSNR (dB) | ΔSSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian σ = 20 | Noisy | 394.409 | 22.1718 | 0.56517 | 0 | 0 |
| Gaussian σ = 20 | Gaussian | 223.252 | 25.4671 | 0.74712 | +3.2954 | +0.18195 |
| Gaussian σ = 20 | Median | 233.990 | 25.0154 | 0.69049 | +2.8436 | +0.12533 |
| Gaussian σ = 20 | Bilateral | 143.561 | 26.6382 | 0.74593 | +4.4665 | +0.18076 |
| Salt-and-pepper 5% | Noisy | 962.690 | 18.3040 | 0.50512 | 0 | 0 |
| Salt-and-pepper 5% | Gaussian | 288.687 | 24.0584 | 0.67621 | +5.7544 | +0.17109 |
| Salt-and-pepper 5% | Median | 163.836 | 27.4110 | 0.85447 | +9.1071 | +0.34936 |
| Salt-and-pepper 5% | Bilateral | 976.515 | 18.2395 | 0.47486 | −0.0644 | −0.03026 |

PSNR decreased in 6 of the 30 filtered cases and SSIM decreased in 8. Under impulse noise, the bilateral filter decreased both scores on all five inputs. With Gaussian noise, the Gaussian filter on `harbor44.tif` reduced PSNR by 0.3631 dB while increasing SSIM by 0.11947. On `forest20.tif`, SSIM fell with Gaussian and median filtering under Gaussian noise and with Gaussian filtering under impulse noise.

### Limitations

PSNR gives every pixel the same spatial importance and can favor smoothing when it reduces squared error. SSIM depends on neighborhood size, scale and channel treatment. Equal weighting of three channels does not model human color sensitivity. Neither score alone establishes how well a narrow pier, a canopy boundary or another task-specific feature survives. These five selected scenes and one noise draw per condition provide a validation check only. They cannot establish results for the full pilot, the evaluation split or land-use classes.

## Reference

Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). [Image quality assessment: From error visibility to structural similarity](https://doi.org/10.1109/TIP.2003.819861). *IEEE Transactions on Image Processing, 13*(4), 600–612.
