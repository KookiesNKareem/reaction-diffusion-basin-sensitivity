from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

Scheme = Literal["fd5", "fd9", "spectral"]
SCHEMES: tuple[Scheme, ...] = ("fd5", "fd9", "spectral")
InitialCondition = Literal["noisy_square", "smooth_disk"]
INITIAL_CONDITIONS: tuple[InitialCondition, ...] = ("noisy_square", "smooth_disk")


@dataclass(frozen=True)
class SimulationConfig:
    n: int = 96
    dx: float = 1.0
    dt: float = 1.0
    steps: int = 1500
    du: float = 0.16
    dv: float = 0.08
    feed: float = 0.035
    kill: float = 0.060
    scheme: Scheme = "fd5"
    seed: int = 0
    patch_fraction: float = 0.10
    background_noise: float = 0.01
    patch_noise: float = 0.02
    initial_filter_sigma: float = 0.0
    initial_condition: InitialCondition = "noisy_square"
    clip_state: bool = False
    blowup_limit: float = 1.0e6


@dataclass
class SimulationResult:
    u: np.ndarray
    v: np.ndarray
    config: SimulationConfig
    completed_steps: int
    stable: bool

    def metadata(self) -> dict[str, float | int | str | bool]:
        return {
            **asdict(self.config),
            "completed_steps": self.completed_steps,
            "stable": self.stable,
        }


def initial_condition(config: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    if config.initial_condition == "smooth_disk":
        u, v = smooth_disk_initial_condition(config)
    elif config.initial_condition == "noisy_square":
        u, v = noisy_square_initial_condition(config)
    else:
        raise ValueError(
            f"initial_condition must be one of {INITIAL_CONDITIONS}, "
            f"got {config.initial_condition!r}"
        )

    if config.initial_filter_sigma > 0.0:
        u = gaussian_lowpass_periodic(u, config.initial_filter_sigma)
        v = gaussian_lowpass_periodic(v, config.initial_filter_sigma)
    return u, v


def noisy_square_initial_condition(config: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.seed)
    n = config.n
    u = np.ones((n, n), dtype=np.float64)
    v = np.zeros((n, n), dtype=np.float64)

    if config.background_noise:
        u += config.background_noise * rng.standard_normal((n, n))
        v += config.background_noise * rng.standard_normal((n, n))

    half_width = max(2, int(round(config.patch_fraction * n)))
    center = n // 2
    patch = slice(center - half_width, center + half_width)

    u_patch = 0.50 + config.patch_noise * rng.standard_normal((2 * half_width, 2 * half_width))
    v_patch = 0.25 + config.patch_noise * rng.standard_normal((2 * half_width, 2 * half_width))
    u[patch, patch] = u_patch
    v[patch, patch] = v_patch

    return u, v


def gaussian_lowpass_periodic(values: np.ndarray, sigma_grid: float) -> np.ndarray:
    if sigma_grid < 0.0:
        raise ValueError("sigma_grid must be nonnegative")
    if sigma_grid == 0.0:
        return np.asarray(values, dtype=np.float64).copy()

    n = values.shape[0]
    theta = 2.0 * np.pi * np.fft.fftfreq(n)
    tx, ty = np.meshgrid(theta, theta, indexing="ij")
    multiplier = np.exp(-0.5 * sigma_grid**2 * (tx**2 + ty**2))
    return np.fft.ifft2(np.fft.fft2(values) * multiplier).real


def smooth_disk_initial_condition(config: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    n = config.n
    length = config.n * config.dx
    x = (np.arange(n, dtype=np.float64) + 0.5) * config.dx - 0.5 * length
    y = (np.arange(n, dtype=np.float64) + 0.5) * config.dx - 0.5 * length
    xx, yy = np.meshgrid(x, y, indexing="ij")
    radius = np.sqrt(xx**2 + yy**2)

    disk_radius = 0.12 * length
    interface_width = max(1.5 * config.dx, 0.015 * length)
    disk = 0.5 * (1.0 - np.tanh((radius - disk_radius) / interface_width))

    rng = np.random.default_rng(config.seed)
    perturb = np.zeros((n, n), dtype=np.float64)
    for mode_x in range(1, 5):
        for mode_y in range(1, 5):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            amplitude = rng.normal(0.0, 1.0) / (mode_x**2 + mode_y**2)
            perturb += amplitude * np.cos(
                2.0 * np.pi * (mode_x * (xx / length) + mode_y * (yy / length)) + phase
            )
    perturb_std = float(np.std(perturb))
    if perturb_std > 0.0:
        perturb = perturb / perturb_std

    u = 1.0 - 0.50 * disk + 0.0025 * perturb
    v = 0.25 * disk + 0.0025 * perturb
    return u, v


def laplacian_eigenvalues(n: int, dx: float, scheme: Scheme) -> np.ndarray:
    theta = 2.0 * np.pi * np.fft.fftfreq(n)
    tx, ty = np.meshgrid(theta, theta, indexing="ij")

    if scheme == "fd5":
        return (2.0 * np.cos(tx) + 2.0 * np.cos(ty) - 4.0) / dx**2

    if scheme == "fd9":
        return (
            -20.0
            + 8.0 * np.cos(tx)
            + 8.0 * np.cos(ty)
            + 4.0 * np.cos(tx) * np.cos(ty)
        ) / (6.0 * dx**2)

    if scheme == "spectral":
        k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
        kx, ky = np.meshgrid(k, k, indexing="ij")
        return -(kx**2 + ky**2)

    raise ValueError(f"Unknown scheme: {scheme}")


def simulate(config: SimulationConfig) -> SimulationResult:
    if config.scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {config.scheme!r}")
    if config.initial_condition not in INITIAL_CONDITIONS:
        raise ValueError(
            f"initial_condition must be one of {INITIAL_CONDITIONS}, "
            f"got {config.initial_condition!r}"
        )
    if config.n <= 0:
        raise ValueError("n must be positive")
    if config.dt <= 0.0:
        raise ValueError("dt must be positive")
    if config.initial_filter_sigma < 0.0:
        raise ValueError("initial_filter_sigma must be nonnegative")

    u, v = initial_condition(config)
    lam = laplacian_eigenvalues(config.n, config.dx, config.scheme)
    denom_u = 1.0 - config.dt * config.du * lam
    denom_v = 1.0 - config.dt * config.dv * lam

    completed_steps = 0
    stable = True

    for step in range(1, config.steps + 1):
        uvv = u * v * v
        reaction_u = -uvv + config.feed * (1.0 - u)
        reaction_v = uvv - (config.feed + config.kill) * v

        u = np.fft.ifft2(np.fft.fft2(u + config.dt * reaction_u) / denom_u).real
        v = np.fft.ifft2(np.fft.fft2(v + config.dt * reaction_v) / denom_v).real

        if config.clip_state:
            u = np.clip(u, 0.0, 1.5)
            v = np.clip(v, 0.0, 1.5)

        completed_steps = step
        max_abs = max(float(np.nanmax(np.abs(u))), float(np.nanmax(np.abs(v))))
        if not np.isfinite(max_abs) or max_abs > config.blowup_limit:
            stable = False
            break

    return SimulationResult(u=u, v=v, config=config, completed_steps=completed_steps, stable=stable)
