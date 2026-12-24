# Final experimental analysis

## Scope and inference

[Stage 9](../run_final_analysis.py) uses the existing Stage 8 evaluation of 1,994 UC Merced aerial images. All comparisons use the frozen Balanced settings. Run `python run_final_analysis.py` in the project environment to reproduce the [results](../results/final_analysis/). Only the Sobel subset requires reading images.

The [statistics table](../results/final_analysis/statistical_tests.csv) separates descriptive, Friedman and Wilcoxon rows. Means, sample standard deviations, median processing times and improvement and loss rates come from the Stage 8 level summaries. Changes use the noisy input as reference. The two-sided 95% intervals for mean PSNR and SSIM use the Student t critical value with 1,993 degrees of freedom and standard error s/√1,994. These are pointwise intervals for individual means.

Each Friedman test matches the three filters by image ID for one noise level and one metric. Kendall's W equals the Friedman statistic divided by 1,994 × 2. Significant tests at α = 0.05 lead to two-sided asymptotic Wilcoxon signed-rank tests on the three paired differences. Exact zeros are omitted and tied absolute differences receive average ranks. Holm adjustment applies within each set of three comparisons. The procedure does not control a single family across all levels and metrics. The signed-rank location interpretation assumes symmetric differences. The CSV includes base-10 log probabilities for very small values that round to zero in floating-point arithmetic.

All 20 Friedman tests and 60 adjusted pairwise tests were significant. The largest adjusted p was 3.79 × 10⁻³⁴. W ranged from 0.574 to 1.000 for PSNR and from 0.602 to 0.993 for SSIM. Practical importance depends on magnitude, metric and runtime. At Gaussian σ = 50, bilateral filtering gained 0.399 dB over Gaussian filtering on average but lost 0.0183 SSIM. Its median duration was 1.1143 ms versus 0.2287 ms.

## Classes and image features

The [class table](../results/final_analysis/class_performance.csv) preserves each filter's mean scores and gains for 21 classes and ten noise conditions. Ranks descend within class and condition. Ties share average ranks. Each airplane mean covers 94 images and each other class mean covers 95. Figure 09 instead uses individual images and includes the noisy input as no filtering. Scores within 1e-12 of the maximum split one win equally.

- Across 105 Gaussian class and level pairs, bilateral filtering led 98 times in PSNR and 87 in SSIM. Gaussian filtering led the remaining pairs.
- Under salt-and-pepper noise, median filtering led all 105 pairs in PSNR and 103 in SSIM. Gaussian filtering led SSIM for agricultural and chaparral scenes at 1% density. At 5%, bilateral filtering reduced forest SSIM by 0.0733 on average.
- At 1% impulse density the unfiltered input had the highest SSIM on 18.46% of individual images.

The [240 Spearman correlations](../results/final_analysis/feature_correlations.csv) link Stage 2 features by image ID to PSNR and SSIM gains, separately by filter and noise condition. Contrast is the within-image standard deviation of gray intensity. The strongest absolute association was between edge density and bilateral PSNR gain at Gaussian σ = 20 (ρ = −0.894). For Gaussian filtering at 20% impulse density, contrast and entropy had correlations of −0.699 and −0.606 with PSNR gain. The largest absolute mean-intensity association was +0.244. These are descriptive associations. Scene content and feature relationships may contribute to them.

## Edge preservation in a 210-image subset

Within each evaluation class, the ten smallest deterministic keys from `noise_seed(42, image_id, "edge_sample", 0)` select the sample. The original noise generator reproduced 420 inputs at Gaussian σ = 20 and 5% impulse density. Each seed and RGB digest matched Stage 8. Figures 07 and 08 use the first sampled harbor and forest images, respectively. The forest panels show the same central 96 × 96 pixels.

OpenCV converts RGB to grayscale and applies 3 × 3 Sobel derivatives in CV_32F with its default reflected border. The gradient magnitude is √(Gx² + Gy²). The [edge table](../results/final_analysis/edge_preservation.csv) gives the Pearson correlation between the flattened original and candidate magnitude maps and the mean absolute pixel difference in raw gradient units. Higher correlation indicates closer spatial agreement. Lower MAE indicates closer gradient strengths. A constant map leaves correlation undefined and MAE valid. All 1,680 observed correlations were defined.

| Condition | Noisy r / MAE | Gaussian r / MAE | Median r / MAE | Bilateral r / MAE |
| --- | ---: | ---: | ---: | ---: |
| Gaussian σ = 20 | 0.8466 / 38.78 | 0.8619 / 36.73 | 0.8531 / 32.54 | **0.9124 / 27.32** |
| Salt-and-pepper 5% | 0.5358 / 60.79 | 0.7161 / 45.85 | **0.9276 / 23.37** | 0.5039 / 57.69 |

Values average individual image scores. These two conditions and 210 images limit generalization. Gradient correlation is sensitive to spatial alignment and can remain high after a change of scale. MAE complements it. The results cover controlled synthetic noise on the UC Merced aerial dataset. Repeated noise levels and timing calls were never counted as additional independent images.
