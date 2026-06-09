from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .grayscott import SCHEMES, Scheme, laplacian_eigenvalues


@dataclass(frozen=True)
class BrusselatorConfig:
    n: int = 128
    dx: float = 0.5
    dt: float = 0.05
    steps: int = 5000
    du: float = 1.0
    dv: float = 16.0
    a: float = 1.0
    b: float = 1.7
    scheme: Scheme = "fd5"
    seed: int = 0
    perturbation: str = "lowpass"
    perturbation_amplitude: float = 0.05
    blowup_limit: float = 1.0e6


@dataclass
class BrusselatorResult:
    u: np.ndarray
    v: np.ndarray
    config: BrusselatorConfig
    completed_steps: int
    stable: bool

    def metadata(self) -> dict[str, float | int | str | bool]:
        return {
            **asdict(self.config),
            "completed_steps": self.completed_steps,
            "stable": self.stable,
        }


def lowpass_noise(n: int, seed: int, modes: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    values = np.zeros((n, n), dtype=np.float64)
    for mx in range(1, modes + 1):
        for my in range(1, modes + 1):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            amp = rng.normal(0.0, 1.0) / (mx**2 + my**2)
            values += amp * np.cos(2.0 * np.pi * (mx * xx + my * yy) + phase)
    std = float(np.std(values))
    return values / std if std > 0.0 else values


def initial_condition(config: BrusselatorConfig) -> tuple[np.ndarray, np.ndarray]:
    u0 = config.a
    v0 = config.b / config.a
    if config.perturbation == "lowpass":
        noise = lowpass_noise(config.n, config.seed)
    elif config.perturbation == "white":
        noise = np.random.default_rng(config.seed).standard_normal((config.n, config.n))
    else:
        raise ValueError("perturbation must be 'lowpass' or 'white'")

    u = u0 + config.perturbation_amplitude * noise
    v = v0 - config.perturbation_amplitude * noise
    return u, v


def simulate(config: BrusselatorConfig) -> BrusselatorResult:
    if config.scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {config.scheme!r}")
    if config.dt <= 0.0:
        raise ValueError("dt must be positive")
    if config.a <= 0.0:
        raise ValueError("a must be positive")

    u, v = initial_condition(config)
    lam = laplacian_eigenvalues(config.n, config.dx, config.scheme)
    denom_u = 1.0 - config.dt * config.du * lam
    denom_v = 1.0 - config.dt * config.dv * lam

    stable = True
    completed_steps = 0

    for step in range(1, config.steps + 1):
        u2v = u * u * v
        reaction_u = config.a - (config.b + 1.0) * u + u2v
        reaction_v = config.b * u - u2v

        u = np.fft.ifft2(np.fft.fft2(u + config.dt * reaction_u) / denom_u).real
        v = np.fft.ifft2(np.fft.fft2(v + config.dt * reaction_v) / denom_v).real

        completed_steps = step
        max_abs = max(float(np.nanmax(np.abs(u))), float(np.nanmax(np.abs(v))))
        if not np.isfinite(max_abs) or max_abs > config.blowup_limit:
            stable = False
            break

    return BrusselatorResult(u=u, v=v, config=config, completed_steps=completed_steps, stable=stable)
