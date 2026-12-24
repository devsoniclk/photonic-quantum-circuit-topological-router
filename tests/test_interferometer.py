"""Tests for Mach-Zehnder Interferometer components and transfer matrices."""

import numpy as np
import pytest

from photonic_quantum_router.interferometer import (
    MachZehnderInterferometer,
    PhaseShifter,
    wrap_phase,
)
from photonic_quantum_router.models import LossModel


def test_phase_shifter_unitarity():
    ps = PhaseShifter(phi=np.pi / 3, mode=1)
    mat = ps.transfer_matrix(n_modes=3)
    assert mat.shape == (3, 3)
    assert np.allclose(mat @ mat.conj().T, np.eye(3))


def test_phase_shifter_with_jitter():
    ps = PhaseShifter(phi=np.pi / 4, mode=0, jitter_std=0.05)
    mat = ps.transfer_matrix(n_modes=2, add_noise=True)
    assert mat.shape == (2, 2)
    assert np.allclose(mat @ mat.conj().T, np.eye(2))


def test_clements_t_matrix_unitarity():
    for theta in [0.0, np.pi / 4, np.pi / 2, 0.732]:
        for phi in [0.0, np.pi / 3, np.pi, 2.45]:
            t = MachZehnderInterferometer.clements_t_matrix(1, 2, theta, phi, n_modes=4)
            assert t.shape == (4, 4)
            assert np.allclose(t @ t.conj().T, np.eye(4), atol=1e-12)


def test_clements_ti_matrix_inverse():
    theta, phi = 0.65, 1.2
    t = MachZehnderInterferometer.clements_t_matrix(0, 1, theta, phi, n_modes=3)
    ti = MachZehnderInterferometer.clements_ti_matrix(0, 1, theta, phi, n_modes=3)
    # Ti is the inverse of T
    assert np.allclose(t @ ti, np.eye(3), atol=1e-12)
    assert np.allclose(ti @ t, np.eye(3), atol=1e-12)


def test_mzi_physical_transfer_matrix_loss():
    model = LossModel(mzi_insertion_loss_db=3.0)  # ~50% power transmission -> ~0.7071 field
    mzi = MachZehnderInterferometer(0, 1, theta=np.pi / 4, phi=0.0, loss_model=model)
    mat = mzi.physical_transfer_matrix(n_modes=2, add_noise=False)
    power = np.sum(np.abs(mat[:, 0]) ** 2)
    assert pytest.approx(power, rel=1e-2) == 0.5


def test_mzi_to_parameters():
    mzi = MachZehnderInterferometer(1, 2, theta=0.5, phi=1.1)
    params = mzi.to_parameters(layer=3)
    assert params.m == 1
    assert params.n == 2
    assert params.layer == 3
    assert params.theta == 0.5
    assert params.phi == 1.1


@pytest.mark.parametrize(
    ("phi", "expected"),
    [
        (0.0, 0.0),
        (np.pi, np.pi),
        (-np.pi / 2, 3 * np.pi / 2),
        (2 * np.pi, 0.0),
        (-1e-17, 0.0),
        (5 * np.pi, np.pi),
    ],
)
def test_wrap_phase_maps_into_zero_to_two_pi(phi, expected):
    wrapped = wrap_phase(phi)
    assert 0.0 <= wrapped < 2 * np.pi
    assert wrapped == pytest.approx(expected)
