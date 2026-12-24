# Data, software and attribution

## Images and study records

The UC Merced Computer Vision Laboratory compiled [UC Merced Land Use](https://vision.ucmerced.edu/datasets/) from aerial imagery. Cite Y. Yang and S. Newsam, [Bag-of-Visual-Words and Spatial Extensions for Land-Use Classification](https://doi.org/10.1145/1869790.1869829), ACM SIGSPATIAL GIS, 2010.

Data available from U.S. Geological Survey, National Geospatial Program. [USGS describes The National Map data as public domain](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map). The [TorchGeo archive mirror](https://huggingface.co/datasets/torchgeo/ucmerced) identifies the original source and USGS terms. The source package excludes the original TIFFs and the full archive. Use the [data instructions](data/README.md) for local acquisition. Verify any additional collection or labeling terms before redistributing the archive. Illustrations of aerial scenes in the academic report and slides derive from this collection.

The acquisition record cites [TorchGeo Contributors, torchgeo/datasets/ucmerced.py](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/ucmerced.py) for the mirror revision. Its code carries the MIT license. The application does not depend on TorchGeo or adopt its training splits. External code adaptations and AI-assisted development are documented in the academic report's source declaration.

## Installed dependencies

The [version list](requirements.txt) pins the direct packages. Setup installs these separately. The links below identify the corresponding upstream releases and notices. The exact license files in each installed distribution also cover bundled components.

| Dependency | Use | License information |
|---|---|---|
| [Python](https://docs.python.org/3/license.html) | Runtime and standard library | PSF license and included notices |
| [NumPy](https://pypi.org/project/numpy/2.5.5/) | Arrays and random draws | BSD-3-Clause with additional component notices |
| [opencv-python](https://pypi.org/project/opencv-python/5.1.0.95/) | Image decoding, filters and gradients | OpenCV Apache-2.0, check wrapper and binary notices |
| [scikit-image](https://pypi.org/project/scikit-image/0.26.0/) | MSE, PSNR, SSIM and entropy | BSD-3-Clause and component notices |
| [pandas](https://pypi.org/project/pandas/3.1.2/) | Aggregation and ranking | BSD-3-Clause |
| [Matplotlib](https://pypi.org/project/matplotlib/3.11.2/) | Plots | Matplotlib license and bundled notices |
| [Pillow](https://pypi.org/project/pillow/13.0.0/) | Image support | MIT-CMU |
| [SciPy](https://pypi.org/project/scipy/1.18.1/) | Statistical inference | BSD-3-Clause and bundled notices |
| [PySide6 and Qt](https://doc.qt.io/qtforpython-6/licenses.html) | Desktop interface | LGPL/GPL or applicable commercial terms. Check each module before binary distribution. |
| [pytest](https://pypi.org/project/pytest/9.2.0/) | Validation | MIT |

The project uses library implementations of the operators. Its integration covers matched noise, parameter selection, archived comparisons and the desktop workflow. No pretrained weights are included. The dataset and third-party licenses are separate from the pending license decision for the project code.
