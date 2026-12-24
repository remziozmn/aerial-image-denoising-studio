"""Tekrarlanabilir RGB gürültüsü üretir ve uygulanan örnekleri doğrudan ölçer."""

import hashlib
import json

import numpy as np


def noise_seed(base_seed, image_id, noise_type, noise_level, repetition_index=0):
    """Koşulu, Python oturumundan ve işlem sırasından bağımsız bir sayıya dönüştürür."""
    # Filtre adı anahtara girmez. Üç yöntem aynı gürültü örneğini paylaşır.
    key = [int(base_seed), str(image_id), noise_type, float(noise_level), int(repetition_index)]
    encoded = json.dumps(key, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _check_rgb(image):
    if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("Boş olmayan H × W × 3 biçiminde uint8 RGB görüntü bekleniyor.")


def _gaussian(image, sigma, rng, mean):
    _check_rgb(image)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Gaussian sigma sonlu ve sıfırdan büyük veya sıfıra eşit olmalıdır.")
    if not np.isfinite(mean):
        raise ValueError("Gaussian ortalaması sonlu olmalıdır.")
    original = image.astype(np.float32)
    raw = rng.normal(loc=mean, scale=sigma, size=image.shape).astype(np.float32)
    values = original + raw
    noisy = np.rint(np.clip(values, 0, 255)).astype(np.uint8)
    return noisy, raw, values


def add_gaussian_noise(image, sigma, rng, mean=0.0):
    """Her RGB bileşenine 0–255 ölçeğinde bağımsız normal gürültü ekler."""
    noisy, _, _ = _gaussian(image, sigma, rng, mean)
    return noisy


def _salt_pepper(image, density, rng, salt_ratio):
    _check_rgb(image)
    if not 0 <= density <= 1:
        raise ValueError("density [0, 1] aralığında olmalıdır.")
    if not 0 <= salt_ratio <= 1:
        raise ValueError("salt_ratio [0, 1] aralığında olmalıdır.")
    height, width = image.shape[:2]
    total = height * width
    selected = round(total * density)
    salt = round(selected * salt_ratio)
    # choice rastgele sıralı, tekrarsız konumlar döndürür. İlk bölüm beyaz olur.
    indices = rng.choice(total, size=selected, replace=False, shuffle=True)
    noisy = image.copy()
    pixels = noisy.reshape(total, 3)
    pixels[indices[:salt]] = 255
    pixels[indices[salt:]] = 0
    return noisy, indices, salt


def add_salt_pepper_noise(image, density, rng, salt_ratio=0.5):
    """Konumları geri koymadan seçer ve her pikselin üç kanalını birlikte değiştirir."""
    noisy, _, _ = _salt_pepper(image, density, rng, salt_ratio)
    return noisy


def generate_noisy_image(image, image_id, noise_type, noise_level, config,
                         repetition_index=0, *, return_details=False):
    """Aynı koşuldan aynı görüntüyü üretir. Ölçümler için yeni çekiliş yapmaz."""
    seed = noise_seed(config["random_seed"], image_id, noise_type, noise_level, repetition_index)
    rng = np.random.default_rng(seed)
    if noise_type == "gaussian":
        mean = config["noise"]["gaussian"]["mean"]
        noisy, raw, values = _gaussian(image, noise_level, rng, mean)
        if not return_details:
            return noisy
        # Fark, kırpma ve yuvarlama tamamlandıktan sonra işaretli aritmetik ile ölçülür.
        difference = noisy.astype(np.float32) - image.astype(np.float32)
        lower = int(np.count_nonzero(values < 0))
        upper = int(np.count_nonzero(values > 255))
        stats = {
            "target_mean": mean, "target_sigma": noise_level,
            "channel_count": image.size,
            "raw_mean": float(raw.mean(dtype=np.float64)),
            "raw_std": float(raw.std(dtype=np.float64)),
            "difference_mean": float(difference.mean(dtype=np.float64)),
            "difference_std": float(difference.std(dtype=np.float64)),
            "lower_clipped_count": lower, "upper_clipped_count": upper,
            "lower_clip_ratio": lower / image.size, "upper_clip_ratio": upper / image.size,
        }
    elif noise_type == "salt_pepper":
        ratio = config["noise"]["salt_pepper"]["salt_ratio"]
        noisy, indices, salt = _salt_pepper(image, noise_level, rng, ratio)
        if not return_details:
            return noisy
        raw = None
        total = image.shape[0] * image.shape[1]
        selected = len(indices)
        changed = int(np.count_nonzero(np.any(noisy != image, axis=2)))
        assigned = noisy.reshape(total, 3)[indices]
        previous = image.reshape(total, 3)[indices]
        stats = {
            "target_density": noise_level, "salt_ratio": ratio,
            "total_pixels": total, "selected_pixels": selected,
            "unique_positions": int(np.unique(indices).size),
            "salt_pixels": int(np.count_nonzero(np.all(assigned[:salt] == 255, axis=1))),
            "pepper_pixels": int(np.count_nonzero(np.all(assigned[salt:] == 0, axis=1))),
            "selected_unchanged": int(np.count_nonzero(np.all(previous == assigned, axis=1))),
            "selection_ratio": selected / total,
            "changed_pixels": changed, "changed_ratio": changed / total,
        }
    else:
        raise ValueError(f"Bilinmeyen gürültü türü: {noise_type}")
    stats["seed"] = seed
    stats["output_sha256"] = hashlib.sha256(noisy.tobytes()).hexdigest()
    return noisy, stats, raw
