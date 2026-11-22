"""Tests for multi-photon Fock state propagation, matrix permanent, and HOM dip."""

import numpy as np
import pytest

from photonic_quantum_router.fock_simulator import (
    FockStateSimulator,
    compute_permanent,
    simulate_hom_dip,
)


def test_permanent_analytic():
    # 2x2 permanent
    m2 = np.array([[1, 2], [3, 4]], dtype=complex)
    # Perm = 1*4 + 2*3 = 10
    assert compute_permanent(m2) == 10.0

    # 3x3 permanent
    m3 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=complex)
    # Perm = 450
    assert compute_permanent(m3) == 450.0


def test_hom_effect_bunching():
    """Hong-Ou-Mandel effect: |1,1> into 50:50 BS bunches into (|2,0> - |0,2>)/sqrt(2).

    Coincidence |1,1> must be 0!
    """
    bs_50_50 = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
    sim = FockStateSimulator(bs_50_50)
    res = sim.simulate((1, 1))

    # Coincidence probability |1,1> is zero
    assert res.probabilities.get("|1,1>", 0.0) == 0.0
    # Bunching probabilities: |2,0> is 0.5, |0,2> is 0.5
    assert pytest.approx(res.probabilities.get("|2,0>", 0.0), abs=1e-5) == 0.5
    assert pytest.approx(res.probabilities.get("|0,2>", 0.0), abs=1e-5) == 0.5
    # Total probability is 1.0
    assert pytest.approx(sum(res.probabilities.values()), abs=1e-5) == 1.0


def test_single_photon_conservation():
    # 3-mode unitary
    u = np.eye(3, dtype=complex)
    sim = FockStateSimulator(u)
    res = sim.simulate((1, 0, 0))
    assert res.probabilities.get("|1,0,0>", 0.0) == 1.0


def test_hom_dip_simulation():
    res = simulate_hom_dip(phase_points=25)
    assert res["hom_visibility"] >= 0.95
    assert res["dip_minimum_prob"] <= 0.05
    assert len(res["phases_rad"]) == 25


def test_dimension_mismatch_raises():
    u = np.eye(2, dtype=complex)
    sim = FockStateSimulator(u)
    with pytest.raises(ValueError, match="Input state mode count"):
        sim.simulate((1, 0, 0))
