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


def test_pic_netlist_cells_are_wired_in_light_order():
    """Every internal net joins one cell output to the next cell input on that mode."""
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    decomp = clements_decompose(u)
    lines = export_pic_netlist(decomp).splitlines()

    header = next(line for line in lines if line.startswith(".SUBCKT"))
    ports = header.split()[2:]
    assert ports == [f"in_{i}" for i in range(4)] + [f"out_{i}" for i in range(4)]

    drivers: dict[str, int] = {}
    sinks: dict[str, int] = {}
    for line in lines:
        fields = line.split()
        if fields and fields[0].startswith("XMZI_"):
            ins, outs = fields[1:3], fields[3:5]
        elif fields and fields[0].startswith("XPS_"):
            ins, outs = fields[1:2], fields[2:3]
        else:
            continue
        for net in ins:
            sinks[net] = sinks.get(net, 0) + 1
        for net in outs:
            drivers[net] = drivers.get(net, 0) + 1

    # Inputs are only read, outputs only driven, and every other net has one of each.
    assert set(sinks) - set(drivers) == {f"in_{i}" for i in range(4)}
    assert set(drivers) - set(sinks) == {f"out_{i}" for i in range(4)}
    assert all(count == 1 for count in drivers.values())
    assert all(count == 1 for count in sinks.values())
