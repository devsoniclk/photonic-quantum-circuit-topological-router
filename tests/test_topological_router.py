"""Tests for topological waveguide routing and delay line matching."""

import pytest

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


@pytest.mark.parametrize(
    "qubits, message",
    [
        ([DualRailQubit(qubit_id="q0", mode_0=1, mode_1=1)], "share input mode 1"),
        (
            [
                DualRailQubit(qubit_id="q0", mode_0=1, mode_1=2),
                DualRailQubit(qubit_id="q1", mode_0=2, mode_1=3),
            ],
            "share input mode 2",
        ),
        ([DualRailQubit(qubit_id="q0", mode_0=1, mode_1=7)], "outside the grid rows"),
        ([DualRailQubit(qubit_id="q0", mode_0=-1, mode_1=0)], "outside the grid rows"),
    ],
)
def test_router_rejects_invalid_rail_modes(qubits, message):
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=6)
    with pytest.raises(ValueError, match=message):
        router.route_dual_rail_qubits(qubits, start_x=0, goal_x=9)


def test_router_rejects_output_modes_that_collide():
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=6)
    qubits = [DualRailQubit(qubit_id="q0", mode_0=1, mode_1=2)]
    with pytest.raises(ValueError, match="share output mode 2"):
        router.route_dual_rail_qubits(qubits, start_x=0, goal_x=9, target_mode_map={1: 2})


def test_router_rejects_columns_outside_the_grid():
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=6)
    qubits = [DualRailQubit(qubit_id="q0", mode_0=1, mode_1=2)]
    with pytest.raises(ValueError, match="goal_x=25"):
        router.route_dual_rail_qubits(qubits, start_x=0, goal_x=25)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"photon_coherence_time_ps": 0.0},
        {"pitch_um": -5.0},
        {"grid_width": 0},
    ],
)
def test_router_rejects_invalid_construction(kwargs):
    with pytest.raises(ValueError):
        TopologicalWaveguideRouter(**kwargs)


def test_bypassed_defects_count_ignores_defects_off_the_grid():
    router = TopologicalWaveguideRouter(
        grid_width=10, grid_height=6, defects={(4, 1), (50, 50), (-1, 2), (3, 6)}
    )
    qubits = [DualRailQubit(qubit_id="q0", mode_0=0, mode_1=1)]
    res = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=9)

    assert res.success is True
    assert res.bypassed_defects_count == 1


def test_delay_padding_never_makes_a_rail_longer_than_the_longest():
    # Rail 0 changes row and rail 1 does not, so their lengths differ by one grid
    # step. A serpentine loop adds two steps, so padding cannot close the gap.
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=8)
    qubits = [DualRailQubit(qubit_id="q0", mode_0=0, mode_1=3)]
    res = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=9, target_mode_map={0: 1})

    lengths = {p.path_id: p.total_length_um for p in res.paths}
    assert lengths == {"q0_rail_0": 200.0, "q0_rail_1": 180.0}
    assert res.max_delay_skew_ps == pytest.approx(20.0 * 2.45 / 299.792458, abs=1e-4)


@pytest.mark.parametrize("defect", [(1.5, 0), (True, 0), (3, 0, 9), ("3", "0"), 7])
def test_router_rejects_defects_that_are_not_integer_pairs(defect):
    # Such a defect never matches a lattice node, so it would be silently ignored,
    # or, for True, would block node (1, 0) as if it were the integer 1.
    with pytest.raises((TypeError, ValueError), match="defect"):
        TopologicalWaveguideRouter(grid_width=10, grid_height=6, defects={defect})


@pytest.mark.parametrize("x, y", [(1.5, 0), (True, 0), ("3", "0")])
def test_add_defect_rejects_non_integer_coordinates(x, y):
    router = TopologicalWaveguideRouter(grid_width=10, grid_height=6)
    with pytest.raises(TypeError, match="defect"):
        router.add_defect(x, y)
    assert router.defects == set()


@pytest.mark.parametrize(
    "kwargs", [{"grid_width": "25"}, {"grid_height": 6.5}, {"grid_width": True}]
)
def test_router_rejects_grid_sizes_that_are_not_integers(kwargs):
    with pytest.raises(TypeError, match=f"{next(iter(kwargs))} must be an integer"):
        TopologicalWaveguideRouter(**kwargs)
