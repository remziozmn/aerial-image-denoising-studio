"""Özgün RGB görüntüyü referans alarak kaliteyi ve filtreleme sonrası değişimi ölçer."""

import math
from numbers import Integral, Real

import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

from .noise import _check_rgb


SSIM_CONSTANTS = {"K1": 0.01, "K2": 0.03}


def _validate_pair(reference, candidate, data_range=255):
    for image in (reference, candidate):
        if not isinstance(image, np.ndarray):
            raise ValueError("Her iki girdi de NumPy dizisi olmalıdır.")
        _check_rgb(image)
    if reference.shape != candidate.shape:
        raise ValueError("Referans ve karşılaştırılan görüntünün boyutları eşleşmelidir.")
    if not isinstance(data_range, Real) or data_range != 255:
        raise ValueError("uint8 RGB görüntüler için data_range 255 olmalıdır.")


def calculate_mse(reference, candidate):
    """Kütüphane çıkarma öncesinde kayan noktaya geçer ve tüm kanalları kullanır."""
    _validate_pair(reference, candidate)
    return float(mean_squared_error(reference, candidate))


def calculate_psnr(reference, candidate, data_range=255):
    """Özdeş görüntülerde sıfıra bölme yapmadan pozitif sonsuz döndürür."""
    _validate_pair(reference, candidate, data_range)
    if np.array_equal(reference, candidate):
        return math.inf
    return float(peak_signal_noise_ratio(reference, candidate, data_range=data_range))


def calculate_ssim(reference, candidate, data_range=255, *, channel_axis=-1,
                   gaussian_weights=True, sigma=1.5, win_size=11, use_sample_covariance=False):
    """Üç kanalın SSIM ortalamasını kırpmadan döndürür."""
    _validate_pair(reference, candidate, data_range)
    if channel_axis != -1:
        raise ValueError("RGB kanalları son eksende olmalıdır (channel_axis=-1).")
    if not isinstance(win_size, Integral) or win_size < 3 or win_size % 2 == 0:
        raise ValueError("SSIM için win_size en az 3 olan tek bir tam sayı olmalıdır.")
    if min(reference.shape[:2]) < win_size:
        raise ValueError(f"SSIM için yükseklik ve genişlik en az {win_size} piksel olmalıdır.")
    if not isinstance(sigma, Real) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("SSIM için sigma pozitif ve sonlu olmalıdır.")
    return float(structural_similarity(
        reference, candidate, data_range=data_range, channel_axis=channel_axis,
        gaussian_weights=gaussian_weights, sigma=sigma, win_size=win_size,
        use_sample_covariance=use_sample_covariance, **SSIM_CONSTANTS,
    ))


def calculate_quality_metrics(reference, candidate, metrics_config):
    """Aynı görüntü çiftini proje yapılandırmasına göre değerlendirir."""
    data_range = metrics_config["data_range"]
    return {
        "mse": calculate_mse(reference, candidate),
        "psnr_db": calculate_psnr(reference, candidate, data_range),
        "ssim": calculate_ssim(reference, candidate, data_range, **metrics_config["ssim"]),
    }


def calculate_quality_improvement(noisy_metrics, filtered_metrics):
    """Tanımsız değişimler için None, tek taraflı sonsuzluk için işaretli sonsuz döndürür."""
    before, after = noisy_metrics["psnr_db"], filtered_metrics["psnr_db"]
    mse = noisy_metrics["mse"]
    reduction = mse - filtered_metrics["mse"]
    return {
        "delta_psnr_db": None if math.isinf(before) and before == after else after - before,
        "delta_ssim": filtered_metrics["ssim"] - noisy_metrics["ssim"],
        "mse_reduction": reduction,
        "mse_reduction_percent": 100 * reduction / mse if mse != 0 else None,
    }
