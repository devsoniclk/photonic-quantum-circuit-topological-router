"""Shared input checks for unitary matrices."""

import numpy as np


def check_unitary(u: np.ndarray, atol: float) -> np.ndarray:
    """Return ``u`` as a complex array after checking it is a finite square unitary matrix."""
    local_u = np.array(u, dtype=np.complex128, copy=True)
    if local_u.ndim != 2 or local_u.shape[0] != local_u.shape[1] or local_u.shape[0] == 0:
        raise ValueError(
            f"Input matrix must be a non-empty square matrix, got shape {local_u.shape}"
        )
    if not np.all(np.isfinite(local_u)):
        raise ValueError("Input matrix contains NaN or infinite entries")

    n_size = local_u.shape[0]
    unitarity_dev = np.max(np.abs(local_u @ local_u.conj().T - np.eye(n_size)))
    if unitarity_dev > atol:
        raise ValueError(
            f"Input matrix is not unitary: max(|U @ U^dag - I|) = {unitarity_dev:.2e} > {atol:.2e}"
        )
    return local_u
