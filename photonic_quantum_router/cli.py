"""Rich CLI interface for photonic circuit decomposition, routing, and simulation."""

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.export import render_ascii_mesh
from photonic_quantum_router.fock_simulator import (
    FockStateSimulator,
    simulate_hom_dip,
)
from photonic_quantum_router.loss_analyzer import CircuitLossAnalyzer
from photonic_quantum_router.models import (
    DualRailQubit,
    LossModel,
)
from photonic_quantum_router.reck import reck_decompose
from photonic_quantum_router.server import _parse_unitary, run_stdio_server
from photonic_quantum_router.topological_router import TopologicalWaveguideRouter

console = Console()


def _cli_unitary(matrix: str, modes: int):
    """Build the named unitary, reporting an unknown name or bad size as a usage error."""
    try:
        return _parse_unitary(matrix, n_modes=modes)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="'--matrix' / '--modes'") from exc


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Universal Photonic Quantum Circuit Topological Router & Compiler CLI."""


@cli.command()
@click.option("--matrix", "-m", default="dft", help="Unitary matrix type (dft, hadamard, random)")
@click.option("--modes", "-n", default=4, type=int, help="Number of spatial modes")
@click.option(
    "--mesh",
    type=click.Choice(["clements", "reck"]),
    default="clements",
    help="Decomposition mesh architecture",
)
@click.option("--ascii-draw", is_flag=True, help="Render ASCII schematic diagram")
def decompose(matrix: str, modes: int, mesh: str, ascii_draw: bool):
    """Compile a unitary operator into Clements or Reck physical MZI mesh."""
    u_mat = _cli_unitary(matrix, modes)
    console.print(f"[bold cyan]Compiling {modes}x{modes} unitary matrix ({matrix})...[/bold cyan]")

    if mesh == "reck":
        res = reck_decompose(u_mat)
        mesh_label = "Reck (Triangular)"
    else:
        res = clements_decompose(u_mat)
        mesh_label = "Clements (Rectangular)"

    table = Table(title=f"Compilation Summary: {mesh_label}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Modes (N)", str(res.num_modes))
    table.add_row("Physical MZIs", str(res.num_mzis))
    table.add_row("Optical Depth", str(res.optical_depth))
    table.add_row("Reconstruction Error", f"{res.reconstruction_error:.2e}")
    table.add_row("Unitary Fidelity", f"{res.unitary_fidelity:.8f}")

    console.print(table)

    if ascii_draw:
        diagram = render_ascii_mesh(res)
        console.print(Panel(diagram, title="Optical Circuit Schematic", expand=False))


@cli.command()
@click.option("--matrix", "-m", default="hadamard", help="Unitary matrix type")
@click.option("--modes", "-n", default=2, type=int, help="Number of modes")
@click.option(
    "--input-photons",
    "-i",
    default="1,1",
    help="Comma-separated input photon counts per mode, e.g. '1,1'",
)
def simulate_fock(matrix: str, modes: int, input_photons: str):
    """Simulate multi-photon Fock state propagation through linear optical mesh."""
    u_mat = _cli_unitary(matrix, modes)
    try:
        input_tuple = tuple(int(x.strip()) for x in input_photons.split(","))
    except ValueError as exc:
        raise click.BadParameter(
            f"expected comma-separated integers, got {input_photons!r}",
            param_hint="--input-photons",
        ) from exc

    console.print(
        f"[bold cyan]Simulating Fock state |{','.join(str(x) for x in input_tuple)}> through {matrix}...[/bold cyan]"
    )
    sim = FockStateSimulator(u_mat)
    try:
        res = sim.simulate(input_tuple)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--input-photons") from exc

    table = Table(title="Output Fock State Distribution")
    table.add_column("Output Fock State", style="cyan")
    table.add_column("Probability", style="magenta")

    for state, prob in res.probabilities.items():
        table.add_row(state, f"{prob:.6f}")

    console.print(table)


@cli.command()
@click.option(
    "--qubits", "-q", default=2, type=click.IntRange(min=1), help="Number of dual-rail qubits"
)
@click.option("--width", default=25, type=int, help="Routing grid width")
@click.option("--height", default=12, type=int, help="Routing grid height")
@click.option(
    "--defects", default="5,2;10,4;15,3", help="Semicolon-separated x,y defect coordinates"
)
def route(qubits: int, width: int, height: int, defects: str):
    """Route dual-rail waveguides across a defective 2D PIC lattice with delay line balancing."""
    defect_list = []
    if defects.strip():
        for pair in defects.split(";"):
            if not pair.strip():
                continue
            parts = pair.split(",")
            try:
                if len(parts) != 2:
                    raise ValueError
                defect_list.append((int(parts[0].strip()), int(parts[1].strip())))
            except ValueError:
                raise click.BadParameter(
                    f"expected x,y integer pairs separated by ';', got {pair.strip()!r}",
                    param_hint="--defects",
                ) from None

    qubit_list = [
        DualRailQubit(qubit_id=f"q{i}", mode_0=2 * i, mode_1=2 * i + 1) for i in range(qubits)
    ]

    try:
        router = TopologicalWaveguideRouter(
            grid_width=width,
            grid_height=height,
            defects=set(defect_list),
        )
        res = router.route_dual_rail_qubits(qubit_list, start_x=0, goal_x=width - 1)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    table = Table(title="Topological Routing Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row(
        "Route Success",
        "[bold green]YES[/bold green]" if res.success else "[bold red]FAILED[/bold red]",
    )
    table.add_row("Qubits Routed", str(res.routed_qubits_count))
    table.add_row("Paths Generated", str(len(res.paths)))
    table.add_row("Max Delay Skew", f"{res.max_delay_skew_ps:.4f} ps")
    table.add_row("HOM Indistinguishability", f"{res.hom_indistinguishability:.4f}")
    table.add_row("Bypassed Defects", str(res.bypassed_defects_count))

    console.print(table)


@cli.command()
@click.option("--points", default=30, type=click.IntRange(min=1), help="Phase sweep sample points")
def hom_dip(points: int):
    """Simulate two-photon Hong-Ou-Mandel quantum interference dip."""
    res = simulate_hom_dip(phase_points=points)
    console.print(
        f"[bold green]Hong-Ou-Mandel Visibility: {res['hom_visibility']:.4f}[/bold green]"
    )
    console.print(f"Minimum Coincidence Probability: {res['dip_minimum_prob']:.6f}")


@cli.command()
@click.option("--matrix", "-m", default="dft", help="Unitary matrix type")
@click.option("--modes", "-n", default=4, type=int, help="Number of modes")
@click.option("--samples", default=40, type=click.IntRange(min=1), help="Monte Carlo trials")
def analyze_loss(matrix: str, modes: int, samples: int):
    """Analyze hardware loss, thermal jitter, and circuit fidelity."""
    u_mat = _cli_unitary(matrix, modes)
    analyzer = CircuitLossAnalyzer(loss_model=LossModel())
    res = analyzer.analyze_tolerance_and_fidelity(u_mat, num_mc_samples=samples)

    table = Table(title=f"Hardware Tolerance Analysis ({samples} Monte Carlo Trials)")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="yellow")

    table.add_row("Ideal Fidelity", f"{res.ideal_fidelity:.6f}")
    table.add_row("Mean Fidelity", f"{res.mean_fidelity:.6f}")
    table.add_row("Fidelity Std Dev", f"{res.std_fidelity:.6f}")
    table.add_row("Worst-Case Fidelity", f"{res.min_fidelity:.6f}")
    table.add_row("Mean HOM Visibility", f"{res.mean_hom_visibility:.4f}")
    table.add_row("Total Insertion Loss", f"{res.total_insertion_loss_db:.2f} dB")

    console.print(table)


@cli.command()
def serve():
    """Start FastMCP JSON-RPC stdio tool execution server."""
    run_stdio_server()


if __name__ == "__main__":
    cli()
