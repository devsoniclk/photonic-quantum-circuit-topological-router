"""Circuit visualization, OpenQASM-photonic, and Silicon Photonics PIC netlist export."""

from typing import Any

from photonic_quantum_router.models import (
    ClementsDecompositionResult,
    ReckDecompositionResult,
    RoutingResult,
)


def render_ascii_mesh(
    decomposition: ClementsDecompositionResult | ReckDecompositionResult,
) -> str:
    """Render an ASCII/Unicode schematic diagram of the linear optical interferometer mesh."""
    n_modes = decomposition.num_modes
    lines = [f"Mode {i:2d} ────" for i in range(n_modes)]

    # Draw columns for each MZI
    for mzi in decomposition.mzis:
        m, n = mzi.m, mzi.n
        # Pad non-active modes
        for i in range(n_modes):
            if i == m:
                lines[i] += "─┬──[MZI]──┬─"
            elif i == n:
                lines[i] += "─┴─────────┴─"
            elif m < i < n:
                lines[i] += "─│─────────│─"
            else:
                lines[i] += "─────────────"

    # Add terminal phase shifters
    for i, phi in enumerate(decomposition.diagonal_phases):
        lines[i] += f"──[PS: {phi:.2f} rad]──> Out {i:2d}"

    header = (
        f"Interferometer Mesh: {n_modes} Modes | {decomposition.num_mzis} MZIs | "
        f"Depth {decomposition.optical_depth}\n"
    )
    return header + "\n".join(lines)


def export_photonic_json(
    decomposition: ClementsDecompositionResult | ReckDecompositionResult,
    routing: RoutingResult | None = None,
) -> dict[str, Any]:
    """Export circuit to standardized JSON specification."""
    data: dict[str, Any] = {
        "schema": "photonic-quantum-circuit-v1",
        "num_modes": decomposition.num_modes,
        "num_mzis": decomposition.num_mzis,
        "optical_depth": decomposition.optical_depth,
        "fidelity": decomposition.unitary_fidelity,
        "reconstruction_error": decomposition.reconstruction_error,
        "mzis": [mzi.model_dump() for mzi in decomposition.mzis],
        "terminal_phases_rad": decomposition.diagonal_phases,
    }

    if routing:
        data["routing"] = routing.model_dump()

    return data


def export_pic_netlist(
    decomposition: ClementsDecompositionResult,
    pitch_x_um: float = 250.0,
    pitch_y_um: float = 127.0,
) -> str:
    """Export Silicon Photonics Photonic Integrated Circuit (PIC) netlist."""
    netlist_lines = [
        "# Silicon Photonics Linear Optical PIC Netlist",
        f"# Modes: {decomposition.num_modes} | MZIs: {decomposition.num_mzis}",
        f"# Horizontal Pitch: {pitch_x_um} um | Vertical Pitch: {pitch_y_um} um",
        "",
    ]
    n_modes = decomposition.num_modes
    ports = [f"in_{i}" for i in range(n_modes)] + [f"out_{i}" for i in range(n_modes)]
    netlist_lines.append(" ".join([".SUBCKT UNIVERSAL_INTERFEROMETER", *ports]))

    # Each mode is one waveguide: the net leaving an MZI is the net entering the next
    # MZI on that mode, so the cells chain from in_i through to out_i.
    current_net = [f"in_{i}" for i in range(n_modes)]
    for idx, mzi in enumerate(decomposition.mzis):
        pos_x = (mzi.layer + 1) * pitch_x_um
        pos_y = mzi.m * pitch_y_um
        out_m, out_n = f"n_{mzi.m}_l{mzi.layer + 1}", f"n_{mzi.n}_l{mzi.layer + 1}"
        line = (
            f"XMZI_{idx:03d} {current_net[mzi.m]} {current_net[mzi.n]} {out_m} {out_n} "
            f"MZI_CELL X={pos_x:.1f} Y={pos_y:.1f} "
            f"THETA={mzi.theta:.5f} PHI={mzi.phi:.5f}"
        )
        netlist_lines.append(line)
        current_net[mzi.m], current_net[mzi.n] = out_m, out_n

    for i, phi in enumerate(decomposition.diagonal_phases):
        pos_x = (decomposition.optical_depth + 1) * pitch_x_um
        pos_y = i * pitch_y_um
        netlist_lines.append(
            f"XPS_{i:02d} {current_net[i]} out_{i} PHASE_SHIFTER_CELL "
            f"X={pos_x:.1f} Y={pos_y:.1f} PHI={phi:.5f}"
        )

    netlist_lines.append(".ENDS UNIVERSAL_INTERFEROMETER")
    return "\n".join(netlist_lines)
