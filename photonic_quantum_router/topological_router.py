"""Topological waveguide router with defect avoidance and optical delay matching."""

import heapq

import numpy as np

from photonic_quantum_router.models import (
    DualRailQubit,
    GridCoordinate,
    LossModel,
    RoutingResult,
    WaveguidePath,
)


def _check_defect(defect: object) -> tuple[int, int]:
    """Return ``defect`` as an ``(x, y)`` tuple of ints.

    Raises ``ValueError`` when it is not a pair and ``TypeError`` when a coordinate is
    not an integer (``bool`` included), since such a defect would never match a node.
    """
    if not isinstance(defect, (tuple, list)) or len(defect) != 2:
        raise ValueError(f"Each defect must be an (x, y) pair of integers, got {defect!r}")
    for value in defect:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"Each defect must be an (x, y) pair of integers, got {defect!r}")
    return int(defect[0]), int(defect[1])


class TopologicalWaveguideRouter:
    """Topological router for dual-rail photonic quantum circuits on 2D planar PIC meshes."""

    def __init__(
        self,
        grid_width: int = 30,
        grid_height: int = 16,
        pitch_um: float = 20.0,
        defects: set[tuple[int, int]] | None = None,
        loss_model: LossModel | None = None,
        photon_coherence_time_ps: float = 0.5,
    ):
        for name, size in (("grid_width", grid_width), ("grid_height", grid_height)):
            if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
                raise TypeError(f"{name} must be an integer, got {size!r}")
        if grid_width < 1 or grid_height < 1:
            raise ValueError(
                f"Grid must be at least 1x1, got width={grid_width}, height={grid_height}"
            )
        if not pitch_um > 0:
            raise ValueError(f"pitch_um must be positive, got {pitch_um}")
        if not photon_coherence_time_ps > 0:
            raise ValueError(
                f"photon_coherence_time_ps must be positive, got {photon_coherence_time_ps}"
            )
        self.width = grid_width
        self.height = grid_height
        self.pitch_um = pitch_um
        self.defects = {_check_defect(d) for d in (defects or set())}
        self.loss_model = loss_model or LossModel()
        self.photon_coherence_time_ps = photon_coherence_time_ps
        # Speed of light in vacuum (um/ps)
        self.c_um_per_ps = 299.792458

    def add_defect(self, x: int, y: int) -> None:
        """Mark a physical mesh location as defective or blocked."""
        self.defects.add(_check_defect((x, y)))

    def _get_neighbors(
        self, current: tuple[int, int], occupied: set[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Return legal adjacent lattice steps."""
        x, y = current
        neighbors = []
        for dx, dy in [(1, 0), (0, 1), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < self.width
                and 0 <= ny < self.height
                and (nx, ny) not in self.defects
                and (nx, ny) not in occupied
            ):
                neighbors.append((nx, ny))
        return neighbors

    def _find_shortest_path(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        occupied: set[tuple[int, int]],
    ) -> list[tuple[int, int]] | None:
        """A* path finding avoiding defects and existing waveguide routes."""
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        h_start = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
        queue: list[tuple[float, int, tuple[int, int], list[tuple[int, int]]]] = [
            (h_start, 0, start, [start])
        ]
        tie = 0

        while queue:
            _f, _, current, path = heapq.heappop(queue)
            if current == goal:
                return path

            current_g = g_score[current]

            for neighbor in self._get_neighbors(current, occupied):
                turn_penalty = 0.0
                if len(path) >= 2:
                    prev = path[-2]
                    dx1, dy1 = current[0] - prev[0], current[1] - prev[1]
                    dx2, dy2 = neighbor[0] - current[0], neighbor[1] - current[1]
                    if (dx1, dy1) != (dx2, dy2):
                        turn_penalty = 0.2

                # Lane discipline: prefer returning to nominal goal row after clearing obstacle
                lane_penalty = 0.5 * abs(neighbor[1] - goal[1])

                tentative_g = current_g + 1.0 + turn_penalty + lane_penalty
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    h = abs(neighbor[0] - goal[0]) + abs(neighbor[1] - goal[1])
                    tie += 1
                    heapq.heappush(queue, (tentative_g + h, tie, neighbor, path + [neighbor]))

        return None

    def _pad_path_for_delay_matching(
        self,
        path: list[tuple[int, int]],
        target_length: int,
        occupied: set[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Insert serpentine delay loops into shorter paths to match optical transit delay."""
        current_path = list(path)
        # Each serpentine loop adds two grid steps, so stop once one more loop would
        # carry the path past the target. Paths whose lengths differ by an odd number
        # of steps are left one step apart rather than made one step too long.
        while len(current_path) + 2 <= target_length:
            expanded = False
            # Look for a straight segment that can be bowed into a serpentine detour
            for i in range(len(current_path) - 1):
                p1 = current_path[i]
                p2 = current_path[i + 1]
                # If moving horizontal
                if p1[1] == p2[1] and abs(p1[0] - p2[0]) == 1:
                    for dy in [1, -1]:
                        s1 = (p1[0], p1[1] + dy)
                        s2 = (p2[0], p2[1] + dy)
                        if (
                            0 <= s1[1] < self.height
                            and 0 <= s2[1] < self.height
                            and s1 not in self.defects
                            and s2 not in self.defects
                            and s1 not in occupied
                            and s2 not in occupied
                            and s1 not in current_path
                            and s2 not in current_path
                        ):
                            # Insert detour: p1 -> s1 -> s2 -> p2
                            current_path = current_path[: i + 1] + [s1, s2] + current_path[i + 1 :]
                            occupied.add(s1)
                            occupied.add(s2)
                            expanded = True
                            break
                    if expanded:
                        break
            if not expanded:
                break
        return current_path

    def route_dual_rail_qubits(
        self,
        qubits: list[DualRailQubit],
        start_x: int = 0,
        goal_x: int | None = None,
        target_mode_map: dict[int, int] | None = None,
    ) -> RoutingResult:
        """Route multiple dual-rail qubits across the grid with obstacle avoidance and delay matching.

        ``goal_x`` defaults to the last grid column. Raises ``ValueError`` when a column or
        mode lies outside the grid or when two rails share an input or output mode.
        """
        if goal_x is None:
            goal_x = self.width - 1
        occupied: set[tuple[int, int]] = set()
        raw_paths: dict[str, list[tuple[int, int]]] = {}
        all_routed = True

        rails: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
        for q in qubits:
            for rail, in_mode in [(0, q.mode_0), (1, q.mode_1)]:
                out_mode = target_mode_map.get(in_mode, in_mode) if target_mode_map else in_mode
                rails.append((f"{q.qubit_id}_rail_{rail}", (start_x, in_mode), (goal_x, out_mode)))

        for label, x in (("start_x", start_x), ("goal_x", goal_x)):
            if not 0 <= x < self.width:
                raise ValueError(f"{label}={x} is outside the grid columns 0..{self.width - 1}")
        for side, index in (("input", 1), ("output", 2)):
            seen: dict[int, str] = {}
            for rail in rails:
                path_id, mode = rail[0], rail[index][1]
                if not 0 <= mode < self.height:
                    raise ValueError(
                        f"{path_id} {side} mode {mode} is outside the grid rows "
                        f"0..{self.height - 1}"
                    )
                if mode in seen:
                    raise ValueError(
                        f"{path_id} and {seen[mode]} share {side} mode {mode}; "
                        "every rail needs its own waveguide"
                    )
                seen[mode] = path_id

        # Input and output ports belong to their own rail: no other waveguide may pass
        # through them, including rails routed before the port's owner.
        terminals = {start for _, start, _ in rails} | {goal for _, _, goal in rails}

        for path_id, start, goal in rails:
            blocked = occupied | (terminals - {start, goal})
            if start in self.defects:
                p = None
            else:
                p = self._find_shortest_path(start, goal, blocked)
            if p is None:
                all_routed = False
                raw_paths[path_id] = [start, goal]
            else:
                raw_paths[path_id] = p
                # Reserve interior nodes to prevent waveguide crossing collisions
                for node in p[1:-1]:
                    occupied.add(node)

        # Equalize optical delays across paths to maintain Hong-Ou-Mandel indistinguishability
        max_len = max((len(p) for p in raw_paths.values()), default=0)
        balanced_paths: dict[str, list[tuple[int, int]]] = {}
        occupied |= terminals
        for path_id, p in raw_paths.items():
            balanced = self._pad_path_for_delay_matching(p, max_len, occupied)
            balanced_paths[path_id] = balanced

        # Compute physical metrics: length, group delay, loss, and bends
        waveguide_paths: list[WaveguidePath] = []
        delays_ps: list[float] = []

        # Effective group velocity v_g = c / n_g
        v_g = self.c_um_per_ps / self.loss_model.effective_refractive_index

        for path_id, coords in balanced_paths.items():
            total_segments = len(coords) - 1
            length_um = total_segments * self.pitch_um
            delay_ps = length_um / v_g
            delays_ps.append(delay_ps)

            # Count 90-degree waveguide bends
            bends = 0
            for i in range(len(coords) - 2):
                p0, p1, p2 = coords[i], coords[i + 1], coords[i + 2]
                v1 = (p1[0] - p0[0], p1[1] - p0[1])
                v2 = (p2[0] - p1[0], p2[1] - p1[1])
                if v1 != v2:
                    bends += 1

            length_cm = length_um * 1e-4
            prop_loss = length_cm * self.loss_model.propagation_loss_db_per_cm
            bend_loss = bends * self.loss_model.bend_loss_db_per_90_deg
            total_loss = prop_loss + bend_loss

            waveguide_paths.append(
                WaveguidePath(
                    path_id=path_id,
                    coordinates=[GridCoordinate(x=c[0], y=c[1]) for c in coords],
                    total_length_um=round(length_um, 2),
                    propagation_loss_db=round(total_loss, 4),
                    delay_ps=round(delay_ps, 4),
                    bends_count=bends,
                )
            )

        max_skew_ps = float(max(delays_ps) - min(delays_ps)) if len(delays_ps) > 1 else 0.0
        # Hong-Ou-Mandel indistinguishability decay: V = exp(-(dt/tau_c)^2)
        hom_indistinguishability = float(
            np.exp(-((max_skew_ps / self.photon_coherence_time_ps) ** 2))
        )
        # A defect outside the lattice never sat in a waveguide's way, so it is not counted.
        on_grid_defects = sum(
            1 for x, y in self.defects if 0 <= x < self.width and 0 <= y < self.height
        )

        return RoutingResult(
            success=all_routed,
            paths=waveguide_paths,
            max_delay_skew_ps=round(max_skew_ps, 4),
            hom_indistinguishability=round(hom_indistinguishability, 4),
            bypassed_defects_count=on_grid_defects,
            routed_qubits_count=len(qubits),
        )
