"""Reck triangular mesh linear optical unitary decomposition algorithm."""

import numpy as np

from photonic_quantum_router._validation import check_unitary
from photonic_quantum_router.interferometer import MachZehnderInterferometer, wrap_phase
from photonic_quantum_router.models import MZIParameters, ReckDecompositionResult


def _factor_output_phases(block: np.ndarray) -> tuple[float, float, complex, complex]:
    """Write a 2x2 unitary as diag(d_m, d_n) @ T(theta, phi) in the Clements T convention."""
    sin_t, cos_t = abs(block[0, 1]), abs(block[1, 1])
    theta = float(np.arctan2(sin_t, cos_t))
    if cos_t > 1e-15:
        d_n = block[1, 1] / cos_t
    else:
        d_n = block[1, 0] / sin_t
    if sin_t > 1e-15:
        d_m = -block[0, 1] / sin_t
    else:
        d_m = block[0, 0] / cos_t
    # The first column of T is exp(i phi) * (cos theta, sin theta).
    lead = block[0, 0] / d_m if cos_t >= sin_t else block[1, 0] / d_n
    phi = float(np.angle(lead))
    return theta, phi, complex(d_m), complex(d_n)


def reck_decompose(u: np.ndarray, atol: float = 1e-11) -> ReckDecompositionResult:
    """Decompose an arbitrary N x N unitary matrix into a triangular Reck mesh.

    Parameters
    ----------
    u : np.ndarray
        Unitary matrix of size N x N.
    atol : float
        Tolerance for unitarity verification.

    Returns
    -------
    ReckDecompositionResult
        Decomposition parameters including triangular MZI configurations, terminal phases,
        reconstruction error, and fidelity.
    """
    u = check_unitary(u, atol)
    local_u = u.copy()
    n_size = local_u.shape[0]

    ops: list[tuple[int, int, float, float]] = []

    # Triangular column-by-column elimination from bottom row up
    for col in range(n_size - 1):
        for row in range(n_size - 1, col, -1):
            m = row - 1
            n = row
            a = local_u[m, col]
            b = local_u[n, col]

            if np.abs(b) < 1e-15:
                theta, phi = 0.0, 0.0
            elif np.abs(a) < 1e-15:
                theta, phi = float(np.pi / 2.0), 0.0
            else:
                theta = float(np.arctan2(np.abs(b), np.abs(a)))
                phi = float(np.angle(b) - np.angle(a))

            # 2x2 inverse rotation to null element U[row, col]
            t_inv = np.array(
                [
                    [np.cos(theta), np.exp(-1j * phi) * np.sin(theta)],
                    [-np.exp(1j * phi) * np.sin(theta), np.cos(theta)],
                ],
                dtype=np.complex128,
            )

            local_u[[m, n], :] = t_inv @ local_u[[m, n], :]
            ops.append((m, n, theta, phi))

    # Elimination leaves U = A_1 ... A_k @ D with each A_i the adjoint of a nulling
    # rotation, so D sits on the input side. Rewrite each A_i @ D as D' @ T_i, with
    # T_i in the Clements T convention, until D is the terminal output layer and
    # U = D' @ T_1 ... T_k. Light crosses T_k first, which is the order built here.
    diag = np.array([local_u[i, i] for i in range(n_size)], dtype=np.complex128)
    physical: list[tuple[int, int, float, float]] = []
    for m, n, theta, phi in reversed(ops):
        block = np.array(
            [
                [np.cos(theta) * diag[m], -np.exp(-1j * phi) * np.sin(theta) * diag[n]],
                [np.exp(1j * phi) * np.sin(theta) * diag[m], np.cos(theta) * diag[n]],
            ],
            dtype=np.complex128,
        )
        new_theta, new_phi, d_m, d_n = _factor_output_phases(block)
        diag[m], diag[n] = d_m, d_n
        physical.append((m, n, new_theta, new_phi))

    diag_phases = [float(np.angle(d)) for d in diag]

    # Assign each MZI to the earliest mesh column after the MZIs it follows.
    mzis: list[MZIParameters] = []
    next_free = [0] * n_size
    for m, n, theta, phi in physical:
        layer = max(next_free[m], next_free[n])
        next_free[m] = next_free[n] = layer + 1
        mzis.append(MZIParameters(m=m, n=n, theta=theta, phi=wrap_phase(phi), layer=layer))

    # Reconstruct from the returned MZIs and terminal phases, in light order
    u_rec = np.eye(n_size, dtype=np.complex128)
    for mzi in mzis:
        t_mat = MachZehnderInterferometer.clements_t_matrix(
            mzi.m, mzi.n, mzi.theta, mzi.phi, n_size
        )
        u_rec = t_mat @ u_rec
    u_rec = np.diag(np.exp(1j * np.array(diag_phases))) @ u_rec
    rec_error = float(np.linalg.norm(u - u_rec))
    trace_prod = np.trace(u.conj().T @ u_rec)
    fidelity = float(np.real((trace_prod * trace_prod.conjugate()) / (n_size**2)))

    return ReckDecompositionResult(
        num_modes=n_size,
        num_mzis=len(mzis),
        optical_depth=max(2 * n_size - 3, 1),
        mzis=mzis,
        diagonal_phases=diag_phases,
        reconstruction_error=rec_error,
        unitary_fidelity=fidelity,
    )


def reck_reconstruct(
    n_size: int,
    ops: list[tuple[int, int, float, float]],
    diag_phases: list[float],
) -> np.ndarray:
    """Reconstruct full N x N unitary matrix from Reck triangular decomposition parameters."""
    u_rec = np.diag(np.exp(1j * np.array(diag_phases, dtype=np.complex128)))

    # Apply reverse adjoint transformations
    for m, n, theta, phi in reversed(ops):
        t_dag = np.array(
            [
                [np.cos(theta), -np.exp(-1j * phi) * np.sin(theta)],
                [np.exp(1j * phi) * np.sin(theta), np.cos(theta)],
            ],
            dtype=np.complex128,
        )
        u_rec[[m, n], :] = t_dag @ u_rec[[m, n], :]

    return u_rec
