"""Hardware loss, thermal crosstalk, and Monte Carlo tolerance analyzer."""

import numpy as np

from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.fock_simulator import FockStateSimulator
from photonic_quantum_router.interferometer import MachZehnderInterferometer
from photonic_quantum_router.models import (
    ClementsDecompositionResult,
    LossModel,
    ToleranceAnalysisResult,
)


class CircuitLossAnalyzer:
    """Evaluates physical insertion losses, stochastic phase fluctuations, and quantum fidelity."""

    def __init__(self, loss_model: LossModel | None = None):
        self.loss_model = loss_model or LossModel()

    def calculate_mesh_insertion_loss_db(self, decomposition: ClementsDecompositionResult) -> float:
        """Calculate total worst-case optical insertion loss through the interferometer mesh in dB."""
        # Optical depth * MZI loss
        depth_loss = decomposition.optical_depth * self.loss_model.mzi_insertion_loss_db
        # Nominal waveguide transit loss across N stages (~200 um per MZI pitch)
        transit_length_cm = (decomposition.optical_depth * 200.0) * 1e-4
        prop_loss = transit_length_cm * self.loss_model.propagation_loss_db_per_cm
        return round(depth_loss + prop_loss, 4)

    def analyze_tolerance_and_fidelity(
        self,
        u_target: np.ndarray,
        num_mc_samples: int = 50,
    ) -> ToleranceAnalysisResult:
        """Monte Carlo analysis of circuit fidelity and HOM visibility under stochastic hardware errors."""
        if isinstance(num_mc_samples, (bool, np.bool_)) or not isinstance(
            num_mc_samples, (int, np.integer)
        ):
            raise TypeError(f"num_mc_samples must be an integer, got {num_mc_samples!r}")
        if num_mc_samples < 1:
            raise ValueError(
                f"Tolerance analysis needs at least one Monte Carlo sample, got {num_mc_samples}"
            )
        decomp = clements_decompose(u_target)
        u_target = np.asarray(u_target, dtype=np.complex128)
        n_modes = decomp.num_modes
        ideal_fidelity = decomp.unitary_fidelity

        fidelities: list[float] = []
        hom_visibilities: list[float] = []

        total_loss_db = self.calculate_mesh_insertion_loss_db(decomp)

        # Baseline 2-photon HOM visibility on modes (0, 1) if n_modes >= 2
        for _ in range(num_mc_samples):
            # Construct perturbed unitary with stochastic phase and splitter deviations
            u_noisy = np.eye(n_modes, dtype=np.complex128)

            for mzi_params in decomp.mzis:
                mzi = MachZehnderInterferometer(
                    m=mzi_params.m,
                    n=mzi_params.n,
                    theta=mzi_params.theta,
                    phi=mzi_params.phi,
                    loss_model=self.loss_model,
                )
                t_mat = mzi.physical_transfer_matrix(n_modes, add_noise=True)
                u_noisy = t_mat @ u_noisy

            # Apply noisy diagonal output phase shifts
            for i, phi in enumerate(decomp.diagonal_phases):
                phi_noisy = phi + np.random.normal(0.0, self.loss_model.phase_jitter_std_rad)
                u_noisy[i, :] *= np.exp(1j * phi_noisy)

            # Normalize for fidelity comparison
            norm_factor = np.linalg.norm(u_noisy, "fro") / np.sqrt(n_modes)
            if norm_factor > 0:
                u_norm = u_noisy / norm_factor
            else:
                u_norm = u_noisy

            tr = np.trace(u_target.conj().T @ u_norm)
            f = float(np.real((tr * tr.conjugate()) / (n_modes**2)))
            fidelities.append(min(max(f, 0.0), 1.0))

            # Sample HOM coincidence dip if 2 or more modes
            if n_modes >= 2:
                # 50:50 sub-block on first two modes
                sub_u = u_norm[:2, :2]
                sub_norm = np.linalg.norm(sub_u, 2)
                if sub_norm > 0:
                    sub_u = sub_u / sub_norm
                sim = FockStateSimulator(sub_u)
                res = sim.simulate((1, 1))
                # simulate() leaves out states with no probability, so a missing
                # |1,1> entry is a fully cancelled coincidence, not a classical one.
                coinc = res.probabilities.get("|1,1>", 0.0)
                # Visibility relative to classical 0.5 limit
                vis = max(0.0, 1.0 - 2.0 * coinc)
                hom_visibilities.append(vis)
            else:
                hom_visibilities.append(1.0)

        mean_f = float(np.mean(fidelities))
        std_f = float(np.std(fidelities))
        min_f = float(np.min(fidelities))
        mean_vis = float(np.mean(hom_visibilities))

        return ToleranceAnalysisResult(
            num_samples=num_mc_samples,
            ideal_fidelity=round(ideal_fidelity, 6),
            mean_fidelity=round(mean_f, 6),
            std_fidelity=round(std_f, 6),
            min_fidelity=round(min_f, 6),
            mean_hom_visibility=round(mean_vis, 4),
            total_insertion_loss_db=total_loss_db,
        )
