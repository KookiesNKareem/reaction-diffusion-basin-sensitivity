import numpy as np

from rdrobust.grayscott import (
    SCHEMES,
    SimulationConfig,
    gaussian_lowpass_periodic,
    initial_condition,
    laplacian_eigenvalues,
    simulate,
)
from rdrobust.metrics import summarize_field
from rdrobust.brusselator import BrusselatorConfig, simulate as simulate_brusselator


def test_laplacian_eigenvalues_are_nonpositive():
    for scheme in SCHEMES:
        lam = laplacian_eigenvalues(32, 1.0, scheme)
        assert np.isclose(lam[0, 0], 0.0)
        assert np.max(lam) <= 1.0e-12


def test_small_simulation_is_finite():
    config = SimulationConfig(n=32, steps=20, feed=0.035, kill=0.060, scheme="fd5", seed=1)
    result = simulate(config)
    assert result.stable
    assert result.completed_steps == 20
    assert np.all(np.isfinite(result.u))
    assert np.all(np.isfinite(result.v))


def test_smooth_disk_simulation_is_finite():
    config = SimulationConfig(
        n=32,
        dx=3.0,
        steps=20,
        feed=0.035,
        kill=0.060,
        scheme="spectral",
        seed=1,
        initial_condition="smooth_disk",
    )
    result = simulate(config)
    assert result.stable
    assert np.all(np.isfinite(result.u))
    assert np.all(np.isfinite(result.v))


def test_initial_filter_reduces_noisy_square_gradient_energy():
    base = SimulationConfig(n=64, seed=3, initial_filter_sigma=0.0)
    filtered = SimulationConfig(n=64, seed=3, initial_filter_sigma=2.0)
    _, v_base = initial_condition(base)
    _, v_filtered = initial_condition(filtered)

    grad_base = np.mean((np.roll(v_base, -1, axis=0) - v_base) ** 2)
    grad_filtered = np.mean((np.roll(v_filtered, -1, axis=0) - v_filtered) ** 2)
    assert grad_filtered < grad_base


def test_zero_lowpass_is_identity():
    rng = np.random.default_rng(0)
    field = rng.standard_normal((16, 16))
    assert np.allclose(gaussian_lowpass_periodic(field, 0.0), field)


def test_homogeneous_field_classification():
    metrics = summarize_field(np.zeros((32, 32)))
    assert metrics["pattern_class"] == "homogeneous"


def test_brusselator_small_simulation_is_finite():
    config = BrusselatorConfig(n=32, dx=1.0, steps=20, dt=0.05, scheme="fd5", seed=0)
    result = simulate_brusselator(config)
    assert result.stable
    assert np.all(np.isfinite(result.u))
    assert np.all(np.isfinite(result.v))
