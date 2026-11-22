"""Photonic Quantum Circuit Topological Router & Interferometer Compiler."""

__version__ = "0.1.0"
__author__ = "Lakshitha Dananjaya"

from photonic_quantum_router.clements import clements_decompose, clements_reconstruct
from photonic_quantum_router.fock_simulator import (
    FockStateSimulator,
    compute_permanent,
    simulate_hom_dip,
)
from photonic_quantum_router.interferometer import MachZehnderInterferometer, PhaseShifter
from photonic_quantum_router.loss_analyzer import CircuitLossAnalyzer
from photonic_quantum_router.models import (
    CircuitMeshType,
    ClementsDecompositionResult,
    DualRailQubit,
    LossModel,
    ReckDecompositionResult,
    RoutingResult,
)
from photonic_quantum_router.reck import reck_decompose, reck_reconstruct
from photonic_quantum_router.topological_router import TopologicalWaveguideRouter

__all__ = [
    "CircuitLossAnalyzer",
    "CircuitMeshType",
    "ClementsDecompositionResult",
    "DualRailQubit",
    "FockStateSimulator",
    "LossModel",
    "MachZehnderInterferometer",
    "PhaseShifter",
    "ReckDecompositionResult",
    "RoutingResult",
    "TopologicalWaveguideRouter",
    "clements_decompose",
    "clements_reconstruct",
    "compute_permanent",
    "reck_decompose",
    "reck_reconstruct",
    "simulate_hom_dip",
]
