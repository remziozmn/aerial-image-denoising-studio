# Filter benchmark methodology

Stage 5 measures elapsed wall time for one OpenCV filtering call on an in-memory RGB array. The [timing CSV](../results/metrics/timing_validation.csv) contains 30 rows, one for each image, noise condition and filter. Each row holds five timings of the same input. The 150 timings describe repeated work on five original images.

## Measurement boundaries

[Filter preparation](../src/filters.py) validates the input, converts the parameters and binds the OpenCV function and its arguments with `functools.partial`. Normal filtering and timing share this implementation. The filter settings and replicated borders are described in the [baseline report](FILTER_IMPLEMENTATION.md).

The [measurement loop](../src/experiments.py) places `time.perf_counter_ns()` immediately before and after the prepared call. Each interval includes the call through the Python binding, processing in OpenCV and the return of its output array. It measures elapsed time as seen by the caller. Timer overhead is left in the measurement.

Reading images, preparing copies, generating noise, verifying digests, checking parameters, comparing arrays, scoring quality, computing statistics, saving reports, plotting and terminal output occur outside the intervals. The loop retains all five arrays until comparison so that replacing the previous output does not release its storage during the next interval. It checks shape, type and every pixel against the first result. The first measured output supplies the quality scores and any image panels.

## Procedure

1. Load [experiment_config.json](../config/experiment_config.json). Save the previous OpenCV thread count and OpenCL state. Request one OpenCV thread, disable OpenCL and check both effective settings. Record the [environment](../results/metrics/benchmark_environment.json) while these settings are active.
2. Match the image IDs from the two Stage 4 class comparisons with the pilot manifest. Check the split metadata, baseline settings, seeds, input digests and filter records. Open only the five selected original TIFFs.
3. Generate one Gaussian input at \(\sigma=20\) and one salt-and-pepper input at \(d=0.05\) for each original. Check the RGB bytes against Stage 3, with base seed 42 and repetition index 0. Measure noisy quality against the original.
4. Warm up each of the three fixed parameter sets three times using the Gaussian-noisy `airplane19.tif` array. The nine untimed calls allow one-time initialization to occur before sampling. They contribute no timing rows or quality scores.
5. For each condition, give the same read-only noisy array to each filter. Run five consecutive calls per filter. Rotate the order by one position for the next condition. The CSV records the one-based `order_position`. Gaussian ran first four times, median three times and bilateral three times.
6. Check repeated outputs and unchanged inputs. Score each method against the original and calculate paired changes. The context manager restores OpenCV settings in a `finally` block, including when a call raises an exception.
7. Write the results and render the figures generated under `results/figures/metrics/`. Figures 05 and 06 use one median per condition and filter. Figure 05 places five image observations over each box. Figure 06 plots their PSNR values against the corresponding medians. The time axes use a labeled logarithmic scale for this run.

`benchmark_filter(image, filter_name, parameters, benchmark_config)` is the standalone interface. It manages the settings, warm-up and measurement of one input and returns the first measured output and a dictionary of timings. The batch runner shares its preparation, warm-up and measurement routines while applying the settings and warm-up once for the batch. OpenCV settings affect other work in the process. Run the benchmark without concurrent changes to those settings.

## Timing statistics

For run \(i\), let \(a_i\) and \(b_i\) denote the two integer counter readings in nanoseconds. Convert the elapsed interval to milliseconds after subtraction.

$$
t_i=\frac{b_i-a_i}{10^6},\qquad
\bar t=\frac{1}{n}\sum_{i=1}^{n}t_i,\qquad n=5.
$$

The primary measure is the median of the five calls. A single slow call can noticeably affect the mean. The median records the middle value of the ordered observations. The reported standard deviation describes the observed five timings using the population convention (`ddof=0`).

$$
t_{\mathrm{med}}=\operatorname{median}(t_1,\ldots,t_5),
\qquad
s=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(t_i-\bar t)^2}.
$$

The table preserves all five raw intervals, mean, median, standard deviation, minimum, maximum and normalized median. The denominator counts spatial pixels once, regardless of the three color components.

$$
t_{\mathrm{MP}}=\frac{t_{\mathrm{med}}}{HW/10^6}
\quad\text{ms per megapixel}.
$$

Each filter's combined time is the median of its ten condition medians. The two noise-specific medians each summarize five images. Noisy rows in the [quality CSV](../results/metrics/quality_metrics_validation.csv) have empty timing fields because they received no filter.

## Recorded environment and results

The run took place on 2026-12-20 at 01:29:40 UTC+03:00. The runner records the local timestamp with its UTC offset, version numbers and effective OpenCV settings. On Windows it requests processor model, physical core count and installed memory from CIM. Missing values remain null when unavailable. No account name, host name or local path is recorded.

| Component | Observed value |
| --- | --- |
| Operating system | Windows 10, build 19045, 64-bit |
| CPU | 11th Gen Intel Core i7-11800H at 2.30 GHz, 8 physical cores, 16 logical processors |
| Installed memory | 16 GiB (17,179,869,184 bytes) |
| Python and libraries | Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0, scikit-image 0.26.0 |
| OpenCV during timing | 1 thread, OpenCL disabled |
| Inputs | Five RGB images, each 256 × 256 pixels, two noise conditions |

| Filter | Gaussian noise (ms) | Salt-and-pepper noise (ms) | Combined median (ms) | Combined median (ms/MP) |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 0.09010 | 0.09040 | 0.09025 | 1.37711 |
| Median | 0.03800 | 0.03820 | 0.03815 | 0.58212 |
| Bilateral | 0.31730 | 0.31110 | 0.31240 | 4.76685 |

All 30 repeat groups had identical outputs. The ten noisy inputs matched the saved seeds and RGB digests. The [benchmark tests](../tests/test_benchmark.py) check the timer boundaries with a controlled clock and exercise actual OpenCV calls, including settings restoration on exceptions. No simulated durations enter the experiment reports.

## Variability and limitations

Scheduling, background activity, cache state, memory allocation, CPU frequency, temperature and library builds can change short measurements. The counter returns nanoseconds, but that unit does not guarantee nanosecond accuracy. Warm-up and rotation reduce some ordering effects. Ten conditions cannot divide evenly among three first positions. Five calls provide a limited description of timing variation.

Normalization helps compare pixel counts. Runtime need not scale linearly with resolution. All five sources have the same dimensions, and each scene contributes to both noise conditions. These data support a check of the measurement procedure on this machine. They cannot establish performance at other resolutions, across the dataset or on other hardware.
