"""RGB görüntüler için OpenCV filtrelerini ortak bir arayüzle uygular."""

import math
from functools import partial
from numbers import Integral, Real

import cv2
import numpy as np

from .noise import _check_rgb


FILTER_NAMES = ("gaussian", "median", "bilateral")


def _validate(image, size, **sigmas):
    if not isinstance(image, np.ndarray):
        raise ValueError("Girdi bir NumPy görüntüsü olmalıdır.")
    _check_rgb(image)
    if not isinstance(size, Integral) or size < 3 or size % 2 == 0:
        raise ValueError("Çekirdek boyutu veya çap en az 3 olan tek bir tam sayı olmalıdır.")
    for name, value in sigmas.items():
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} pozitif ve sonlu bir sayı olmalıdır.")


def _prepare_gaussian(image, kernel_size, sigma_x, sigma_y):
    _validate(image, kernel_size, sigma_x=sigma_x, sigma_y=sigma_y)
    size = int(kernel_size)
    return partial(
        cv2.GaussianBlur,
        image, (size, size), sigmaX=float(sigma_x), sigmaY=float(sigma_y),
        borderType=cv2.BORDER_REPLICATE,
    )


def _prepare_median(image, kernel_size):
    _validate(image, kernel_size)
    return partial(cv2.medianBlur, image, int(kernel_size))


def _prepare_bilateral(image, diameter, sigma_color, sigma_space):
    _validate(image, diameter, sigma_color=sigma_color, sigma_space=sigma_space)
    return partial(
        cv2.bilateralFilter,
        image, d=int(diameter), sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space),
        borderType=cv2.BORDER_REPLICATE,
    )


def apply_gaussian_filter(image, kernel_size, sigma_x, sigma_y):
    """Gauss çekirdeğinin uzamsal standart sapmaları piksel birimindedir."""
    return _prepare_gaussian(image, kernel_size, sigma_x, sigma_y)()


def apply_median_filter(image, kernel_size):
    """OpenCV medyanı her renk kanalında ayrı hesaplar ve sınır piksellerini yineler."""
    return _prepare_median(image, kernel_size)()


def apply_bilateral_filter(image, diameter, sigma_color, sigma_space):
    """Renk benzerliğini üç kanallı görüntü üzerinde birlikte değerlendirir."""
    return _prepare_bilateral(image, diameter, sigma_color, sigma_space)()


def prepare_filter(image, filter_name, parameters):
    """Girdiyi doğrular ve ölçüm için yalnızca OpenCV çağrısını hazırlar."""
    functions = {
        "gaussian": _prepare_gaussian,
        "median": _prepare_median,
        "bilateral": _prepare_bilateral,
    }
    if filter_name not in FILTER_NAMES:
        raise ValueError(f"Bilinmeyen filtre: {filter_name}. Seçenekler: {', '.join(FILTER_NAMES)}")
    try:
        return functions[filter_name](image, **parameters)
    except TypeError as exc:
        raise ValueError(f"{filter_name} filtre parametreleri geçersiz: {exc}") from exc


def apply_filter(image, filter_name, parameters):
    """Verilen filtreyi yapılandırmadaki adlandırılmış parametrelerle çalıştırır."""
    return prepare_filter(image, filter_name, parameters)()


def apply_all_filters(noisy_image, filter_config):
    """Üç filtreyi aynı salt okunur girdiyle çalıştırır, çıktıları zincirlemez."""
    if not isinstance(filter_config, dict) or set(filter_config) != set(FILTER_NAMES):
        raise ValueError("Yapılandırmada gaussian, median ve bilateral filtreleri bulunmalıdır.")
    if not isinstance(noisy_image, np.ndarray):
        raise ValueError("Girdi bir NumPy görüntüsü olmalıdır.")
    source = noisy_image.view()
    source.flags.writeable = False
    return {name: apply_filter(source, name, filter_config[name]) for name in FILTER_NAMES}
