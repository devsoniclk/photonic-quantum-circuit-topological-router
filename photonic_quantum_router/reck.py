"""Reck triangular mesh linear optical unitary decomposition algorithm."""

import numpy as np

from photonic_quantum_router.models import MZIParameters, ReckDecompositionResult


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
    local_u = np.array(u, dtype=np.complex128, copy=True)
    n_size = local_u.shape[0]

    # Verify input matrix is unitary
    unitarity_dev = np.max(np.abs(local_u @ local_u.conj().T - np.eye(n_size)))
    if unitarity_dev > atol:
        raise ValueError(
            f"Input matrix is not unitary: max(|U @ U^dag - I|) = {unitarity_dev:.2e} > {atol:.2e}"
        )

    mzis: list[MZIParameters] = []
    ops: list[tuple[int, int, float, float]] = []

    # Triangular column-by-column elimination from bottom row up
    layer_idx = 0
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
            mzis.append(
                MZIParameters(
                    m=m,
                    n=n,
                    theta=theta,
                    phi=phi,
                    layer=layer_idx,
                )
            )
            layer_idx += 1

    diag_phases = [float(np.angle(local_u[i, i])) for i in range(n_size)]

    # Reconstruct and evaluate precision
    u_rec = reck_reconstruct(n_size, ops, diag_phases)
    rec_error = float(np.max(np.abs(u - u_rec)))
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
