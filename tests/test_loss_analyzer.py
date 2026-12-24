"""Tests for hardware loss analysis and Monte Carlo tolerance calculations."""

import numpy as np
import pytest

from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.loss_analyzer import CircuitLossAnalyzer
from photonic_quantum_router.models import LossModel


def test_loss_calculation():
    u = np.eye(4, dtype=complex)
    decomp = clements_decompose(u)

    model = LossModel(mzi_insertion_loss_db=0.3, propagation_loss_db_per_cm=2.0)
    analyzer = CircuitLossAnalyzer(loss_model=model)
    loss = analyzer.calculate_mesh_insertion_loss_db(decomp)
    assert loss > 0.0


def test_tolerance_monte_carlo():
    # 2x2 Hadamard
    h = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
    model = LossModel(phase_jitter_std_rad=0.02, splitting_ratio_error_std=0.01)
    analyzer = CircuitLossAnalyzer(loss_model=model)

    res = analyzer.analyze_tolerance_and_fidelity(h, num_mc_samples=30)
    assert res.num_samples == 30
    assert 0.95 <= res.mean_fidelity <= 1.0
    assert 0.0 <= res.std_fidelity <= 0.05
    assert res.mean_hom_visibility > 0.8


def test_noise_free_tolerance_matches_ideal_fidelity():
    """With every noise and loss source switched off, the Monte Carlo circuit is the target."""
    rng = np.random.default_rng(7)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, _ = np.linalg.qr(h)

    model = LossModel(
        phase_jitter_std_rad=0.0,
        splitting_ratio_error_std=0.0,
        mzi_insertion_loss_db=0.0,
    )
    res = CircuitLossAnalyzer(loss_model=model).analyze_tolerance_and_fidelity(u, num_mc_samples=3)

    assert res.ideal_fidelity > 0.999999
    assert res.mean_fidelity > 0.999999
    assert res.min_fidelity > 0.999999


@pytest.mark.parametrize("samples", [0, -3])
def test_tolerance_analysis_needs_at_least_one_sample(samples):
    analyzer = CircuitLossAnalyzer()
    with pytest.raises(ValueError, match="at least one Monte Carlo sample"):
        analyzer.analyze_tolerance_and_fidelity(np.eye(2, dtype=complex), num_mc_samples=samples)


def test_tolerance_analysis_accepts_a_nested_list():
    """clements_decompose takes a nested list, so the analysis built on it must too."""
    h = [[2**-0.5, 2**-0.5], [2**-0.5, -(2**-0.5)]]
    analyzer = CircuitLossAnalyzer(loss_model=LossModel(phase_jitter_std_rad=0.0))
    res = analyzer.analyze_tolerance_and_fidelity(h, num_mc_samples=3)

    assert res.num_samples == 3
    assert res.ideal_fidelity == pytest.approx(1.0)
    assert 0.0 <= res.mean_fidelity <= 1.0


@pytest.mark.parametrize("samples", ["3", 2.5, True])
def test_tolerance_analysis_rejects_sample_counts_that_are_not_integers(samples):
    analyzer = CircuitLossAnalyzer()
    with pytest.raises(TypeError, match="num_mc_samples must be an integer"):
        analyzer.analyze_tolerance_and_fidelity(np.eye(2, dtype=complex), num_mc_samples=samples)


def test_noise_free_beam_splitter_reports_full_hom_visibility():
    """A perfect 50:50 splitter cancels the |1,1> coincidence, which is full visibility."""
    h = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
    model = LossModel(phase_jitter_std_rad=0.0, splitting_ratio_error_std=0.0)
    res = CircuitLossAnalyzer(loss_model=model).analyze_tolerance_and_fidelity(h, num_mc_samples=3)

    assert res.mean_hom_visibility == pytest.approx(1.0)
