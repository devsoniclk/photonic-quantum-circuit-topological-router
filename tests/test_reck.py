"""Tests for Reck triangular mesh decomposition."""

import numpy as np
import pytest

from photonic_quantum_router.reck import reck_decompose


def random_unitary(n: int) -> np.ndarray:
    """Generate Haar-random N x N unitary matrix."""
    h = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    q, r = np.linalg.qr(h)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph


@pytest.mark.parametrize("n_modes", [2, 3, 4, 5])
def test_reck_decomposition_accuracy(n_modes: int):
    u = random_unitary(n_modes)
    res = reck_decompose(u)

    expected_mzis = n_modes * (n_modes - 1) // 2
    assert res.num_modes == n_modes
    assert res.num_mzis == expected_mzis
    assert res.optical_depth == max(2 * n_modes - 3, 1)
    assert res.reconstruction_error < 1e-10
    assert pytest.approx(res.unitary_fidelity, abs=1e-8) == 1.0


def test_reck_identity():
    u = np.eye(3, dtype=complex)
    res = reck_decompose(u)
    assert res.reconstruction_error < 1e-12
    assert pytest.approx(res.unitary_fidelity, abs=1e-10) == 1.0


def test_reck_non_unitary_raises():
    non_u = np.array([[2.0, 0.0], [0.0, 1.0]], dtype=complex)
    with pytest.raises(ValueError, match="Input matrix is not unitary"):
        reck_decompose(non_u)


@pytest.mark.parametrize(
    "bad",
    [
        np.full((2, 2), np.nan, dtype=complex),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=complex),
        np.zeros((0, 0), dtype=complex),
    ],
)
def test_reck_rejects_malformed_matrices(bad):
    with pytest.raises(ValueError, match="Input matrix"):
        reck_decompose(bad)
