"""Clements rectangular mesh linear optical unitary decomposition algorithm."""

import numpy as np

from photonic_quantum_router.interferometer import MachZehnderInterferometer
from photonic_quantum_router.models import ClementsDecompositionResult, MZIParameters


def _null_ti(m: int, n: int, u: np.ndarray) -> list[float]:
    """Nullifies element (m, n) of matrix U using inverse transformation Ti."""
    n_size = u.shape[0]
    if np.abs(u[m, n]) < 1e-15:
        theta, phi = 0.0, 0.0
    elif np.abs(u[m, n + 1]) < 1e-15:
        theta, phi = np.pi / 2.0, 0.0
    else:
        r = u[m, n] / u[m, n + 1]
        theta = float(np.arctan(np.abs(r)))
        phi = float(np.angle(r))
    return [n, n + 1, theta, phi, n_size]


def _null_t(n: int, m: int, u: np.ndarray) -> list[float]:
    """Nullifies element (n, m) of matrix U using transformation T."""
    n_size = u.shape[0]
    if np.abs(u[n, m]) < 1e-15:
        theta, phi = 0.0, 0.0
    elif np.abs(u[n - 1, m]) < 1e-15:
        theta, phi = np.pi / 2.0, 0.0
    else:
        r = -u[n, m] / u[n - 1, m]
        theta = float(np.arctan(np.abs(r)))
        phi = float(np.angle(r))
    return [n - 1, n, theta, phi, n_size]


def clements_decompose(u: np.ndarray, atol: float = 1e-11) -> ClementsDecompositionResult:
    """Decompose an arbitrary N x N unitary matrix into a rectangular Clements mesh.

    Parameters
    ----------
    u : np.ndarray
        Unitary matrix of size N x N.
    atol : float
        Tolerance for unitarity verification.

    Returns
    -------
    ClementsDecompositionResult
        Decomposition parameters including physical MZI configurations, terminal phases,
        reconstruction error, and fidelity.
    """
    local_u = np.array(u, dtype=np.complex128, copy=True)
    n_size = local_u.shape[0]

    # Verify input matrix is unitary
    unitarity_dev = np.max(np.abs(local_u @ local_u.conj().T - np.eye(n_size)))
    if unitarity_dev > atol:
        raise ValueError(
            f"Input matrix is not unitary: max(|U @ U^dag - I|) = {unitarity_dev:.2e} > {atol:.2e}"
        )

    ti_list = []
    t_list = []

    # Clements elimination loop alternating directions
    for k, i in enumerate(range(n_size - 2, -1, -1)):
        if k % 2 == 0:
            for j in reversed(range(n_size - 1 - i)):
                ti_params = _null_ti(i + j + 1, j, local_u)
                ti_list.append(ti_params)
                ti_mat = MachZehnderInterferometer.clements_ti_matrix(
                    int(ti_params[0]),
                    int(ti_params[1]),
                    ti_params[2],
                    ti_params[3],
                    n_size,
                )
                local_u = local_u @ ti_mat
        else:
            for j in range(n_size - 1 - i):
                t_params = _null_t(i + j + 1, j, local_u)
                t_list.append(t_params)
                t_mat = MachZehnderInterferometer.clements_t_matrix(
                    int(t_params[0]),
                    int(t_params[1]),
                    t_params[2],
                    t_params[3],
                    n_size,
                )
                local_u = t_mat @ local_u

    # After elimination, T_k ... T_1 @ U @ Ti_1 ... Ti_m = D, so
    # U = T_1^dag ... T_k^dag @ D @ T(ti_m) ... T(ti_1). Move D to the output
    # side by rewriting each T^dag @ D as D' @ T', which leaves U = D' times a
    # product of T blocks that light traverses in order.
    diag = np.array([local_u[i, i] for i in range(n_size)], dtype=np.complex128)
    moved: list[tuple[int, int, float, float]] = []
    for p in reversed(t_list):
        m, n, theta = int(p[0]), int(p[1]), float(p[2])
        phi = float(p[3])
        d_m, d_n = diag[m], diag[n]
        moved.append((m, n, theta, float(np.angle(-d_m / d_n))))
        diag[m] = -np.exp(-1j * phi) * d_n

    diag_phases = [float(np.angle(d)) for d in diag]

    # Physical order: the right-hand Ti blocks act first, then the moved T blocks.
    physical: list[tuple[int, int, float, float]] = [
        (int(p[0]), int(p[1]), float(p[2]), float(p[3])) for p in ti_list
    ] + moved

    # Assign each MZI to the earliest mesh column after the MZIs it follows.
    mzis: list[MZIParameters] = []
    next_free = [0] * n_size
    for m, n, theta, phi in physical:
        layer = max(next_free[m], next_free[n])
        next_free[m] = next_free[n] = layer + 1
        mzis.append(MZIParameters(m=m, n=n, theta=theta, phi=phi, layer=layer))

    # Reconstruct and evaluate precision
    u_rec = np.eye(n_size, dtype=np.complex128)
    for mzi in mzis:
        t_mat = MachZehnderInterferometer.clements_t_matrix(
            mzi.m, mzi.n, mzi.theta, mzi.phi, n_size
        )
        u_rec = t_mat @ u_rec
    u_rec = np.diag(np.exp(1j * np.array(diag_phases))) @ u_rec
    rec_error = float(np.max(np.abs(u - u_rec)))
    trace_prod = np.trace(u.conj().T @ u_rec)
    fidelity = float(np.real((trace_prod * trace_prod.conjugate()) / (n_size**2)))

    return ClementsDecompositionResult(
        num_modes=n_size,
        num_mzis=len(mzis),
        optical_depth=n_size,
        mzis=mzis,
        diagonal_phases=diag_phases,
        reconstruction_error=rec_error,
        unitary_fidelity=fidelity,
    )


def clements_reconstruct(
    n_size: int,
    t_list: list[list[float]],
    ti_list: list[list[float]],
    diag_phases: list[float],
) -> np.ndarray:
    """Reconstruct full N x N unitary matrix from Clements decomposition parameters."""
    diag_mat = np.diag(np.exp(1j * np.array(diag_phases, dtype=np.complex128)))

    # Left product: L = T_k @ ... @ T_1
    left_mat = np.eye(n_size, dtype=np.complex128)
    for p in t_list:
        t_mat = MachZehnderInterferometer.clements_t_matrix(
            int(p[0]), int(p[1]), p[2], p[3], n_size
        )
        left_mat = t_mat @ left_mat

    # Right product: R = Ti_1 @ ... @ Ti_m
    right_mat = np.eye(n_size, dtype=np.complex128)
    for p in ti_list:
        ti_mat = MachZehnderInterferometer.clements_ti_matrix(
            int(p[0]), int(p[1]), p[2], p[3], n_size
        )
        right_mat = right_mat @ ti_mat

    # U = L^dag @ D @ R^dag
    return left_mat.conj().T @ diag_mat @ right_mat.conj().T
