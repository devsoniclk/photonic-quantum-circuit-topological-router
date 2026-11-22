"""Example: Topological dual-rail routing with physical defect avoidance."""

from photonic_quantum_router.models import DualRailQubit
from photonic_quantum_router.topological_router import TopologicalWaveguideRouter


def main():
    print("=== Fault-Tolerant Topological Waveguide Routing ===")
    router = TopologicalWaveguideRouter(grid_width=30, grid_height=14)

    # Insert simulated fabrication defects
    defects = [(8, 2), (8, 3), (15, 6), (15, 7), (20, 1)]
    for d in defects:
        router.add_defect(d[0], d[1])

    qubits = [
        DualRailQubit(qubit_id="q0", mode_0=2, mode_1=3),
        DualRailQubit(qubit_id="q1", mode_0=6, mode_1=7),
    ]

    res = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=28)
    print(f"Routing Successful: {res.success}")
    print(f"Qubits Routed: {res.routed_qubits_count}")
    print(f"Bypassed Defects: {res.bypassed_defects_count}")
    print(f"Max Delay Skew: {res.max_delay_skew_ps:.4f} ps")
    print(f"HOM Indistinguishability: {res.hom_indistinguishability:.4f}")

    for path in res.paths:
        print(
            f"Path {path.path_id}: Length {path.total_length_um} um | "
            f"Loss {path.propagation_loss_db} dB | Bends {path.bends_count}"
        )


if __name__ == "__main__":
    main()
