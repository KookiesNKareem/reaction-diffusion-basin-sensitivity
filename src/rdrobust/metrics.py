from __future__ import annotations

import numpy as np
from scipy import ndimage


def spectral_metrics(field: np.ndarray, dx: float = 1.0) -> dict[str, float]:
    centered = np.asarray(field, dtype=np.float64) - float(np.mean(field))
    power = np.abs(np.fft.fft2(centered)) ** 2

    n = field.shape[0]
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    radius = np.sqrt(kx**2 + ky**2)
    angle = np.arctan2(ky, kx)

    mask = radius > 0.0
    p_raw = power[mask]
    total = float(np.sum(p_raw))
    if total <= 1.0e-30:
        return {
            "dominant_k": 0.0,
            "mean_k": 0.0,
            "spectral_entropy": 0.0,
            "anisotropy": 0.0,
        }

    p = p_raw / total
    r = radius[mask]
    a = angle[mask]
    entropy = float(-np.sum(p * np.log(p + 1.0e-300)) / np.log(p.size))
    anisotropy = float(np.abs(np.sum(p * np.exp(2.0j * a))))

    return {
        "dominant_k": float(r[np.argmax(p_raw)]),
        "mean_k": float(np.sum(p * r)),
        "spectral_entropy": entropy,
        "anisotropy": anisotropy,
    }


def component_metrics(field: np.ndarray) -> dict[str, float]:
    values = np.asarray(field, dtype=np.float64)
    threshold = float(np.mean(values) + np.std(values))
    mask = values > threshold
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))

    if count:
        sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
        mean_component_area = float(np.mean(sizes))
    else:
        mean_component_area = 0.0

    return {
        "threshold_area_fraction": float(np.mean(mask)),
        "component_count": float(count),
        "component_density": float(count / values.size),
        "mean_component_area": mean_component_area,
    }


def classify_pattern(metrics: dict[str, float], stable: bool) -> str:
    if not stable:
        return "unstable"

    v_std = metrics["v_std"]
    if v_std < 1.0e-3:
        return "homogeneous"

    if metrics["anisotropy"] > 0.38 and metrics["spectral_entropy"] < 0.72:
        return "stripe_like"

    if metrics["component_density"] > 2.0e-4 and metrics["threshold_area_fraction"] < 0.35:
        return "spot_like"

    return "mixed"


def summarize_field(field: np.ndarray, dx: float = 1.0, stable: bool = True) -> dict[str, float | str]:
    values = np.asarray(field, dtype=np.float64)
    grad_x = np.roll(values, -1, axis=0) - values
    grad_y = np.roll(values, -1, axis=1) - values

    metrics: dict[str, float | str] = {
        "v_mean": float(np.mean(values)),
        "v_std": float(np.std(values)),
        "v_min": float(np.min(values)),
        "v_max": float(np.max(values)),
        "gradient_energy": float(np.mean(grad_x**2 + grad_y**2) / dx**2),
    }
    metrics.update(spectral_metrics(values, dx=dx))
    metrics.update(component_metrics(values))
    metrics["pattern_class"] = classify_pattern(metrics, stable=stable)
    return metrics
