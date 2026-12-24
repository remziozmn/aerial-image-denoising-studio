# Aerial Image Denoising Studio user guide

Extract the application, run `Setup.bat` once and open `Run_App.bat`. Use the left sidebar to switch pages. The language controls switch between English and Turkish without clearing the current selection.

## Dashboard

Read the full-study counts and change the noise family or metric on the chart. Open a preview to inspect that image, or open Dataset Explorer to browse the library. The sample count indicates how many images are available locally.

## Dataset Explorer

Filter by class or search by filename. Select a thumbnail, step through the matches or choose a random image. Scroll to zoom, drag to pan and use the fit or reset controls to reframe the image. The information panel shows file properties, image statistics and the original study partition. Selecting another image clears results for the previous one.

## Noise Studio

Select Gaussian or salt-and-pepper noise, set the level and seed, then choose **Generate Noise**. Compare the noisy preview with the clean reference. Inspect the histogram or difference view. **New Realization** changes the noise sample while retaining the settings. **Generate Noise** reproduces the first realization.

## Denoising Studio

With a noisy input ready, choose Gaussian, Median or Bilateral. Select a preset or adjust the parameters manually, then choose **Apply Filter**. Use the split view to check boundaries. Higher PSNR and SSIM and lower MSE indicate closer agreement with the original. Optimized presets require a recorded noise level.

## Filter Comparison

Check the noise settings, select a preset and choose **Compare All Filters**. All three outputs share the same noisy input. Inspect the same region across the previews or switch to difference maps and the measurement table. A new realization changes the common input.

## Smart Recommendation

Choose a tested noise type, level and priority. Use all classes or a specific class when supported. The ranking reflects previous measurements. **Apply Recommended Filter** runs the first choice on the selected image. Compare its actual metrics with the study averages. Edge recommendations require all classes and either Gaussian σ = 20 or 5% salt-and-pepper noise.

## Analytics

Use Overview, Noise Analysis, Filter Performance, Optimization, Class Analysis, Statistics, Edge Preservation and Processing Time to explore the published study. Change the controls in each tab to narrow the results. Live experiments do not update these tables.

## Settings

Set the language, theme, startup page, noise defaults, parameter mode, synchronized viewing and export preferences. The application saves preferences locally. Use the image memory option to restore your selection at startup.

## Export Results

Open **Export Results** on a studio or comparison page. Select a writable folder outside the dataset, configuration and published results. Choose **Current experiment** for images, metrics and the JSON settings, then **Export Current Experiment**. Individual images, maps and tables depend on the results available. Use PNG or TIFF for images. Dashboard and Analytics offer chart export as PNG or PDF. Existing filenames receive numeric suffixes when necessary.

## Example: airplane image

1. In Dataset Explorer, search for `airplane62.tif` and select its thumbnail.
2. In Noise Studio, choose Gaussian Noise, set σ to 20 and the seed to 42, then click **Generate Noise**.
3. Open Filter Comparison. Keep the same noise settings, choose **Balanced** and click **Compare All Filters**. Check the wing boundaries and compare PSNR and SSIM.
4. In Smart Recommendation, choose Gaussian σ = 20, all classes and Balanced. Click **Apply Recommended Filter**. Read the measured result for this airplane.
5. Return to Filter Comparison without changing the image. Choose **Export Results**, select **Current experiment**, set PNG and 300 DPI, choose a destination and save.
