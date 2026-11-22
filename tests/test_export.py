"""Tests for circuit schematic rendering, JSON, and PIC netlist export."""

import numpy as np

from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.export import (
    export_photonic_json,
    export_pic_netlist,
    render_ascii_mesh,
)
from photonic_quantum_router.models import DualRailQubit
from photonic_quantum_router.topological_router import TopologicalWaveguideRouter


def test_render_ascii_mesh():
    u = np.eye(3, dtype=complex)
    decomp = clements_decompose(u)
    text = render_ascii_mesh(decomp)
    assert "Interferometer Mesh: 3 Modes" in text
    assert "Mode  0" in text
    assert "[MZI]" in text


def test_export_photonic_json():
    u = np.eye(2, dtype=complex)
    decomp = clements_decompose(u)
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=6)
    routing = router.route_dual_rail_qubits([DualRailQubit(qubit_id="q0", mode_0=0, mode_1=1)])

    data = export_photonic_json(decomp, routing=routing)
    assert data["schema"] == "photonic-quantum-circuit-v1"
    assert data["num_modes"] == 2
    assert "routing" in data


def test_export_pic_netlist():
    u = np.eye(3, dtype=complex)
    decomp = clements_decompose(u)
    netlist = export_pic_netlist(decomp)
    assert ".SUBCKT UNIVERSAL_INTERFEROMETER" in netlist
    assert "XMZI_000" in netlist
    assert ".ENDS UNIVERSAL_INTERFEROMETER" in netlist
