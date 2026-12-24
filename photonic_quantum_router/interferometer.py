"""Mach-Zehnder Interferometer (MZI) component and transfer matrix physics."""

import numpy as np

from photonic_quantum_router.models import LossModel, MZIParameters

_TWO_PI = 2.0 * np.pi


def wrap_phase(phi: float) -> float:
    """Return the phase ``phi`` mapped into ``[0, 2*pi)``, the range a phase shifter is set in."""
    wrapped = float(np.mod(phi, _TWO_PI))
    # np.mod of a tiny negative phase rounds up to exactly 2*pi, which is phase 0.
    return 0.0 if wrapped >= _TWO_PI else wrapped


class PhaseShifter:
    """Thermo-optic or electro-optic phase shifter component."""

    def __init__(self, phi: float, mode: int, jitter_std: float = 0.0):
        self.phi = float(phi)
        self.mode = int(mode)
        self.jitter_std = float(jitter_std)

    def transfer_matrix(self, n_modes: int, add_noise: bool = False) -> np.ndarray:
        """Generate N x N unitary operator for single-mode phase shift."""
        mat = np.eye(n_modes, dtype=np.complex128)
        actual_phi = self.phi
        if add_noise and self.jitter_std > 0.0:
            actual_phi += np.random.normal(0.0, self.jitter_std)
        mat[self.mode, self.mode] = np.exp(1j * actual_phi)
        return mat


class MachZehnderInterferometer:
    """Physical 2-mode Mach-Zehnder Interferometer composed of two 50:50 couplers and phase shifters."""

    def __init__(
        self,
        m: int,
        n: int,
        theta: float,
        phi: float,
        loss_model: LossModel | None = None,
    ):
        self.m = int(m)
        self.n = int(n)
        self.theta = float(theta)
        self.phi = float(phi)
        self.loss_model = loss_model or LossModel()

    @staticmethod
    def clements_t_matrix(m: int, n: int, theta: float, phi: float, n_modes: int) -> np.ndarray:
        """Clements 2x2 transformation embedded into N x N unitary operator.

        T(m, n, theta, phi) =
          [exp(i*phi)*cos(theta)   -sin(theta)]
          [exp(i*phi)*sin(theta)    cos(theta)]
        """
        mat = np.eye(n_modes, dtype=np.complex128)
        mat[m, m] = np.exp(1j * phi) * np.cos(theta)
        mat[m, n] = -np.sin(theta)
        mat[n, m] = np.exp(1j * phi) * np.sin(theta)
        mat[n, n] = np.cos(theta)
        return mat

    @staticmethod
    def clements_ti_matrix(m: int, n: int, theta: float, phi: float, n_modes: int) -> np.ndarray:
        """Inverse Clements T matrix for left/right elimination."""
        return np.transpose(MachZehnderInterferometer.clements_t_matrix(m, n, theta, -phi, n_modes))

    def physical_transfer_matrix(
        self,
        n_modes: int,
        add_noise: bool = False,
    ) -> np.ndarray:
        """Calculate physically realistic transfer matrix including loss, phase jitter, and coupler errors."""
        theta_actual = self.theta
        phi_actual = self.phi

        if add_noise and self.loss_model.phase_jitter_std_rad > 0.0:
            theta_actual += np.random.normal(0.0, self.loss_model.phase_jitter_std_rad)
            phi_actual += np.random.normal(0.0, self.loss_model.phase_jitter_std_rad)

        # Base Clements 2x2 transformation
        mat = np.eye(n_modes, dtype=np.complex128)
        c2x2 = np.array(
            [
                [np.exp(1j * phi_actual) * np.cos(theta_actual), -np.sin(theta_actual)],
                [np.exp(1j * phi_actual) * np.sin(theta_actual), np.cos(theta_actual)],
            ],
            dtype=np.complex128,
        )

        # Beam splitter split-ratio imperfection: R = 0.5 + dR
        if add_noise and self.loss_model.splitting_ratio_error_std > 0.0:
            dr = np.random.normal(0.0, self.loss_model.splitting_ratio_error_std)
            # Imperfect beam splitter creates cross-talk perturbation
            perturb = np.array([[1.0 - dr, dr], [dr, 1.0 - dr]], dtype=np.complex128)
            c2x2 = c2x2 @ perturb

        # Component insertion loss: transmission factor sqrt(10^(-loss/10))
        if self.loss_model.mzi_insertion_loss_db > 0.0:
            transmission = np.sqrt(10.0 ** (-self.loss_model.mzi_insertion_loss_db / 10.0))
            c2x2 = transmission * c2x2

        mat[self.m, self.m] = c2x2[0, 0]
        mat[self.m, self.n] = c2x2[0, 1]
        mat[self.n, self.m] = c2x2[1, 0]
        mat[self.n, self.n] = c2x2[1, 1]

        return mat

    def to_parameters(self, layer: int = 0) -> MZIParameters:
        """Convert component to serialization model."""
        return MZIParameters(
            m=self.m,
            n=self.n,
            theta=self.theta,
            phi=self.phi,
            layer=layer,
            insertion_loss_db=self.loss_model.mzi_insertion_loss_db,
        )
