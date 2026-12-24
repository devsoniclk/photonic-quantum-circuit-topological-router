"""Tests for Clements rectangular mesh decomposition."""

import numpy as np
import pytest

from photonic_quantum_router.clements import clements_decompose


def random_unitary(n: int) -> np.ndarray:
    """Generate Haar-random N x N unitary matrix."""
    h = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    q, r = np.linalg.qr(h)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph


@pytest.mark.parametrize("n_modes", [2, 3, 4, 5, 6])
def test_clements_decomposition_accuracy(n_modes: int):
    u = random_unitary(n_modes)
    res = clements_decompose(u)

    expected_mzis = n_modes * (n_modes - 1) // 2
    assert res.num_modes == n_modes
    assert res.num_mzis == expected_mzis
    assert res.optical_depth == n_modes
    assert res.reconstruction_error < 1e-10
    assert pytest.approx(res.unitary_fidelity, abs=1e-8) == 1.0


def test_clements_identity():
    u = np.eye(4, dtype=complex)
    res = clements_decompose(u)
    assert res.reconstruction_error < 1e-12
    assert pytest.approx(res.unitary_fidelity, abs=1e-10) == 1.0


def test_clements_hadamard_2x2():
    h = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
    res = clements_decompose(h)
    assert res.num_mzis == 1
    assert res.reconstruction_error < 1e-12
    assert pytest.approx(res.unitary_fidelity, abs=1e-10) == 1.0


def test_clements_non_unitary_raises():
    non_u = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    with pytest.raises(ValueError, match="Input matrix is not unitary"):
        clements_decompose(non_u)


@pytest.mark.parametrize("n_modes", [3, 4, 5, 6])
def test_clements_mzi_list_rebuilds_the_unitary(n_modes: int):
    """Applying the returned MZIs in order, then the terminal phases, must give U back."""
    from photonic_quantum_router.interferometer import MachZehnderInterferometer

    u = random_unitary(n_modes)
    res = clements_decompose(u)

    rebuilt = np.eye(n_modes, dtype=complex)
    for mzi in res.mzis:
        rebuilt = (
            MachZehnderInterferometer.clements_t_matrix(mzi.m, mzi.n, mzi.theta, mzi.phi, n_modes)
            @ rebuilt
        )
    rebuilt = np.diag(np.exp(1j * np.array(res.diagonal_phases))) @ rebuilt

    assert np.max(np.abs(rebuilt - u)) < 1e-10
    # The rectangular mesh fills exactly N columns.
    assert sorted({mzi.layer for mzi in res.mzis}) == list(range(n_modes))


@pytest.mark.parametrize(
    "bad",
    [
        np.full((2, 2), np.nan, dtype=complex),
        np.array([[np.inf, 0.0], [0.0, 1.0]], dtype=complex),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=complex),
        np.zeros((0, 0), dtype=complex),
        np.array([1.0, 0.0], dtype=complex),
    ],
)
def test_clements_rejects_malformed_matrices(bad):
    with pytest.raises(ValueError, match="Input matrix"):
        clements_decompose(bad)
