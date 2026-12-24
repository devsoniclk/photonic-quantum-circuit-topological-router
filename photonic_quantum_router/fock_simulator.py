"""Multi-photon Fock state propagation, matrix permanent, and quantum gate simulator."""

import math
from itertools import combinations_with_replacement
from typing import Any

import numpy as np

from photonic_quantum_router.models import FockStateSimulationResult


def compute_permanent(matrix: np.ndarray) -> complex:
    """Compute matrix permanent using Ryser formula with Gray code ordering.

    Time complexity: O(n * 2^n).
    """
    n = matrix.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    if n == 1:
        return complex(matrix[0, 0])
    if n == 2:
        return complex(matrix[0, 0] * matrix[1, 1] + matrix[0, 1] * matrix[1, 0])

    row_comb = np.zeros(n, dtype=np.complex128)
    total = 0.0 + 0.0j
    prev_gray = 0

    for k in range(1, 1 << n):
        gray = k ^ (k >> 1)
        diff = gray ^ prev_gray
        j = int(np.log2(diff))
        sign = 1 if (gray & diff) else -1
        row_comb += sign * matrix[:, j]

        prod = np.prod(row_comb)
        weight = (gray).bit_count()
        total += ((-1) ** (n - weight)) * prod
        prev_gray = gray

    return total


class FockStateSimulator:
    """Linear optical multi-photon Fock state quantum simulator."""

    def __init__(self, unitary_matrix: np.ndarray):
        self.u = np.array(unitary_matrix, dtype=np.complex128)
        if self.u.ndim != 2 or self.u.shape[0] != self.u.shape[1] or self.u.shape[0] == 0:
            raise ValueError(
                f"Circuit matrix must be a non-empty square matrix, got shape {self.u.shape}"
            )
        self.num_modes = self.u.shape[0]

    def _check_state(self, state: tuple[int, ...], label: str) -> tuple[int, ...]:
        """Return ``state`` as plain ints after checking it is a valid Fock occupation."""
        if len(state) != self.num_modes:
            raise ValueError(
                f"{label} state mode count {len(state)} != circuit modes {self.num_modes}"
            )
        counts = []
        for count in state:
            if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
                raise TypeError(f"{label} state photon counts must be integers, got {state}")
            if count < 0:
                raise ValueError(f"{label} state photon counts must not be negative, got {state}")
            counts.append(int(count))
        return tuple(counts)

    def _generate_fock_basis(self, num_photons: int) -> list[tuple[int, ...]]:
        """Generate all Fock state occupation number configurations for fixed photon count."""
        basis = []
        for comb in combinations_with_replacement(range(self.num_modes), num_photons):
            state = [0] * self.num_modes
            for mode_idx in comb:
                state[mode_idx] += 1
            basis.append(tuple(state))
        return basis

    def transition_amplitude(
        self, input_state: tuple[int, ...], output_state: tuple[int, ...]
    ) -> complex:
        """Calculate transition amplitude <output | U | input> using matrix permanent.

        <m | U | n> = Perm(U_{st}) / sqrt(prod(n_i!) * prod(m_j!))
        """
        input_state = self._check_state(input_state, "Input")
        output_state = self._check_state(output_state, "Output")
        if sum(input_state) != sum(output_state):
            return 0.0 + 0.0j

        total_photons = sum(input_state)
        if total_photons == 0:
            return 1.0 + 0.0j

        # Construct repeated submatrix U_st
        # Repeat columns according to input photon counts
        col_indices = []
        for mode, count in enumerate(input_state):
            col_indices.extend([mode] * count)

        # Repeat rows according to output photon counts
        row_indices = []
        for mode, count in enumerate(output_state):
            row_indices.extend([mode] * count)

        u_sub = self.u[np.ix_(row_indices, col_indices)]
        perm = compute_permanent(u_sub)

        # Normalization factor
        norm_in = math.prod(math.factorial(n) for n in input_state)
        norm_out = math.prod(math.factorial(m) for m in output_state)
        normalization = math.sqrt(norm_in * norm_out)

        return perm / normalization

    def simulate(self, input_state: tuple[int, ...]) -> FockStateSimulationResult:
        """Simulate photon distribution probabilities over all output Fock states."""
        input_state = self._check_state(input_state, "Input")
        num_photons = sum(input_state)
        basis = self._generate_fock_basis(num_photons)
        probs: dict[str, float] = {}

        for out_state in basis:
            amp = self.transition_amplitude(input_state, out_state)
            p = float(np.real(amp * amp.conjugate()))
            if p > 1e-12:
                key = "|" + ",".join(str(x) for x in out_state) + ">"
                probs[key] = round(p, 6)

        return FockStateSimulationResult(
            num_modes=self.num_modes,
            num_photons=num_photons,
            input_state=input_state,
            probabilities=probs,
        )


def simulate_hom_dip(
    phase_points: int = 40,
) -> dict[str, Any]:
    """Simulate Hong-Ou-Mandel two-photon quantum interference dip curve."""
    if isinstance(phase_points, (bool, np.bool_)) or not isinstance(
        phase_points, (int, np.integer)
    ):
        raise TypeError(f"phase_points must be an integer, got {phase_points!r}")
    if phase_points < 1:
        raise ValueError(f"The HOM sweep needs at least one phase point, got {phase_points}")
    phases = np.linspace(0.0, np.pi, phase_points)
    coincidences = []

    for phi in phases:
        # Beam splitter with variable internal phase/delay
        # BS = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]] with phase phi on mode 0
        u = np.array(
            [
                [
                    np.cos(np.pi / 4.0),
                    -np.sin(np.pi / 4.0) * np.exp(1j * phi),
                ],
                [
                    np.sin(np.pi / 4.0),
                    np.cos(np.pi / 4.0) * np.exp(1j * phi),
                ],
            ],
            dtype=np.complex128,
        )
        sim = FockStateSimulator(u)
        res = sim.simulate((1, 1))
        # Coincidence is |1, 1>
        coinc = res.probabilities.get("|1,1>", 0.0)
        coincidences.append(coinc)

    max_c = max(coincidences) if coincidences else 1.0
    min_c = min(coincidences) if coincidences else 0.0
    visibility = float((max_c - min_c) / max_c) if max_c > 0 else 1.0

    return {
        "phases_rad": [float(p) for p in phases],
        "coincidence_probabilities": [float(c) for c in coincidences],
        "hom_visibility": round(visibility, 4),
        "dip_minimum_prob": round(float(min_c), 6),
    }
