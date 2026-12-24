"""Tests for topological waveguide routing and delay line matching."""

from photonic_quantum_router.models import DualRailQubit
from photonic_quantum_router.topological_router import TopologicalWaveguideRouter


def test_topological_router_basic():
    router = TopologicalWaveguideRouter(grid_width=15, grid_height=8)
    qubits = [DualRailQubit(qubit_id="q0", mode_0=1, mode_1=2)]
    res = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=14)

    assert res.success is True
    assert res.routed_qubits_count == 1
    assert len(res.paths) == 2
    assert res.hom_indistinguishability >= 0.99


def test_topological_router_defect_avoidance():
    # Place a defect right on the direct path of mode 1 at x=5
    router = TopologicalWaveguideRouter(grid_width=15, grid_height=8)
    router.add_defect(5, 1)

    qubits = [DualRailQubit(qubit_id="q0", mode_0=1, mode_1=3)]
    res = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=14)

    assert res.success is True
    path0 = res.paths[0]
    coords = [(c.x, c.y) for c in path0.coordinates]
    # Defect (5, 1) must not be in the path
    assert (5, 1) not in coords
    assert res.bypassed_defects_count == 1


def test_delay_skew_and_hom_visibility():
    router = TopologicalWaveguideRouter(grid_width=20, grid_height=10, photon_coherence_time_ps=0.5)
    # Add multiple defects forcing detour
    for y in range(1, 4):
        router.add_defect(8, y)

    qubits = [
        DualRailQubit(qubit_id="q0", mode_0=1, mode_1=2),
        DualRailQubit(qubit_id="q1", mode_0=4, mode_1=5),
    ]
    res = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=19)

    assert res.success is True
    assert res.max_delay_skew_ps >= 0.0
    assert 0.0 <= res.hom_indistinguishability <= 1.0


def _cells(res):
    seen: dict[tuple[int, int], int] = {}
    for path in res.paths:
        for c in path.coordinates:
            seen[(c.x, c.y)] = seen.get((c.x, c.y), 0) + 1
    return seen


def test_detour_does_not_run_through_another_rails_input_port():
    # The defect next to rail 0's input pushes its detour towards row 2, which is
    # where rail 1 enters the lattice. Waveguides must never share a cell.
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=6)
    router.add_defect(1, 1)
    res = router.route_dual_rail_qubits(
        [DualRailQubit(qubit_id="q0", mode_0=1, mode_1=2)], start_x=0, goal_x=9
    )

    assert res.success is True
    shared = {cell: n for cell, n in _cells(res).items() if n > 1}
    assert shared == {}


def test_defective_input_port_is_not_routed():
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=5)
    router.add_defect(0, 1)
    res = router.route_dual_rail_qubits(
        [DualRailQubit(qubit_id="q0", mode_0=1, mode_1=3)], start_x=0, goal_x=9
    )

    assert res.success is False
