"""Pydantic data models for linear optical quantum circuits and topological routing."""

from enum import Enum

from pydantic import BaseModel, Field


class CircuitMeshType(str, Enum):
    """Interferometer mesh topology geometry."""

    CLEMENTS_RECTANGULAR = "clements_rectangular"
    RECK_TRIANGULAR = "reck_triangular"


class MZIParameters(BaseModel):
    """Parameters of a single Mach-Zehnder Interferometer (MZI) beam splitter block."""

    m: int = Field(description="Upper mode index (0-indexed)")
    n: int = Field(description="Lower mode index (0-indexed, typically m+1)")
    theta: float = Field(description="Internal phase shift angle in radians [0, pi/2]")
    phi: float = Field(description="External phase shift angle in radians [0, 2*pi)")
    layer: int = Field(default=0, description="Optical depth layer or column index")
    insertion_loss_db: float = Field(
        default=0.0, description="Insertion loss of this component in dB"
    )
    phase_jitter_rad: float = Field(default=0.0, description="Simulated stochastic phase noise")


class ClementsDecompositionResult(BaseModel):
    """Result of Clements rectangular mesh unitary decomposition."""

    num_modes: int = Field(description="Total number of spatial optical modes N")
    num_mzis: int = Field(description="Number of physical MZI units N*(N-1)/2")
    optical_depth: int = Field(description="Circuit optical depth (N for Clements)")
    mzis: list[MZIParameters] = Field(description="Ordered physical MZI configurations")
    diagonal_phases: list[float] = Field(description="Terminal output phase shift angles [rad]")
    reconstruction_error: float = Field(description="Frobenius norm difference ||U - U_rec||")
    unitary_fidelity: float = Field(description="Fidelity |Tr(U_target^dag @ U_rec)|^2 / N^2")


class ReckDecompositionResult(BaseModel):
    """Result of Reck triangular mesh unitary decomposition."""

    num_modes: int = Field(description="Total number of spatial optical modes N")
    num_mzis: int = Field(description="Number of physical MZI units N*(N-1)/2")
    optical_depth: int = Field(description="Circuit optical depth (2N-3 for Reck)")
    mzis: list[MZIParameters] = Field(description="Ordered physical MZI configurations")
    diagonal_phases: list[float] = Field(description="Terminal output phase shift angles [rad]")
    reconstruction_error: float = Field(description="Frobenius norm difference ||U - U_rec||")
    unitary_fidelity: float = Field(description="Fidelity |Tr(U_target^dag @ U_rec)|^2 / N^2")


class DualRailQubit(BaseModel):
    """Dual-rail photonic qubit definition using two orthogonal spatial modes."""

    qubit_id: str = Field(description="Identifier of logical qubit")
    mode_0: int = Field(description="Spatial mode representing logical |0>")
    mode_1: int = Field(description="Spatial mode representing logical |1>")


class GridCoordinate(BaseModel):
    """Discrete coordinate in a 2D photonic routing mesh lattice."""

    x: int = Field(description="Horizontal coordinate / column index")
    y: int = Field(description="Vertical coordinate / waveguide mode index")

    def __hash__(self) -> int:
        return hash((self.x, self.y))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, GridCoordinate):
            return self.x == other.x and self.y == other.y
        return False


class WaveguidePath(BaseModel):
    """Routed spatial waveguide path through 2D routing grid."""

    path_id: str = Field(description="Identifier of routed signal or qubit rail")
    coordinates: list[GridCoordinate] = Field(description="Sequence of grid coordinates")
    total_length_um: float = Field(description="Physical length in micrometers")
    propagation_loss_db: float = Field(description="Total propagation and bending loss in dB")
    delay_ps: float = Field(description="Optical group delay in picoseconds")
    bends_count: int = Field(description="Number of 90-degree waveguide bends")


class RoutingResult(BaseModel):
    """Result of topological dual-rail waveguide routing over a defective lattice."""

    success: bool = Field(description="Whether all paths were successfully routed")
    paths: list[WaveguidePath] = Field(description="Individual waveguide paths")
    max_delay_skew_ps: float = Field(description="Maximum path delay difference in ps")
    hom_indistinguishability: float = Field(
        description="Photon temporal overlap indistinguishability [0.0 to 1.0]"
    )
    bypassed_defects_count: int = Field(description="Number of physical lattice defects avoided")
    routed_qubits_count: int = Field(description="Number of dual-rail qubits routed")


class LossModel(BaseModel):
    """Physical hardware loss and imperfection parameters for silicon photonics."""

    propagation_loss_db_per_cm: float = Field(
        default=1.5, description="Waveguide propagation loss in dB/cm"
    )
    bend_loss_db_per_90_deg: float = Field(
        default=0.02, description="Loss per 90-degree circular Euler bend in dB"
    )
    mzi_insertion_loss_db: float = Field(
        default=0.25, description="Loss per MZI beam splitter unit in dB"
    )
    phase_jitter_std_rad: float = Field(
        default=0.01, description="Standard deviation of thermal/electrical phase noise in rad"
    )
    splitting_ratio_error_std: float = Field(
        default=0.01, description="Standard deviation of 50:50 directional coupler split error"
    )
    effective_refractive_index: float = Field(
        default=2.45, description="Group index n_g of silicon strip waveguide at 1550nm"
    )


class ToleranceAnalysisResult(BaseModel):
    """Monte Carlo hardware tolerance and stochastic noise sensitivity analysis."""

    num_samples: int = Field(description="Number of Monte Carlo perturbation trials")
    ideal_fidelity: float = Field(description="Fidelity without hardware noise")
    mean_fidelity: float = Field(description="Mean circuit fidelity under tolerances")
    std_fidelity: float = Field(description="Standard deviation of circuit fidelity")
    min_fidelity: float = Field(description="Worst-case observed fidelity")
    mean_hom_visibility: float = Field(
        description="Hong-Ou-Mandel interference visibility under imperfections"
    )
    total_insertion_loss_db: float = Field(
        description="Total optical insertion loss across circuit"
    )


class FockStateSimulationResult(BaseModel):
    """Result of multi-photon Fock state propagation through linear optical mesh."""

    num_modes: int = Field(description="Number of spatial modes")
    num_photons: int = Field(description="Total photon count")
    input_state: tuple[int, ...] = Field(
        description="Input Fock occupation numbers |n_1, ..., n_N>"
    )
    probabilities: dict[str, float] = Field(
        description="Output Fock state probabilities P(|m_1, ..., m_N>)"
    )
    hom_visibility: float | None = Field(
        default=None, description="Calculated Hong-Ou-Mandel visibility (if applicable)"
    )
