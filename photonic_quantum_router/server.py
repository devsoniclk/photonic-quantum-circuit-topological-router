"""FastMCP JSON-RPC stdio tool execution server."""

import json
import sys
from typing import Any

import numpy as np

from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.export import (
    export_photonic_json,
    export_pic_netlist,
    render_ascii_mesh,
)
from photonic_quantum_router.fock_simulator import (
    FockStateSimulator,
    simulate_hom_dip,
)
from photonic_quantum_router.loss_analyzer import CircuitLossAnalyzer
from photonic_quantum_router.models import (
    CircuitMeshType,
    DualRailQubit,
    LossModel,
)
from photonic_quantum_router.reck import reck_decompose
from photonic_quantum_router.topological_router import (
    TopologicalWaveguideRouter,
    _check_defect,
)

NAMED_UNITARIES = ("hadamard", "h", "dft", "fourier", "random", "haar")
EXPORT_FORMATS = ("json", "ascii", "netlist")


def _parse_unitary(u_raw: Any, n_modes: int = 4) -> np.ndarray:
    """Helper to parse or generate a unitary matrix from tool arguments.

    A string names a built in matrix (one of ``NAMED_UNITARIES``) of size ``n_modes``;
    anything else is read as a nested list of numbers. Raises ``ValueError`` for an
    unknown name, a mode count the named matrix cannot have, or a list that is not
    a matrix of numbers.
    """
    if isinstance(u_raw, str):
        name = u_raw.strip().lower()
        if name not in NAMED_UNITARIES:
            raise ValueError(
                f"Unknown unitary {u_raw!r}: expected one of {', '.join(NAMED_UNITARIES)} "
                "or a nested list of numbers"
            )
        min_modes = 2 if name in ("hadamard", "h") else 1
        if isinstance(n_modes, bool) or not isinstance(n_modes, int) or n_modes < min_modes:
            raise ValueError(
                f"The {name} unitary needs an integer mode count of at least {min_modes}, "
                f"got {n_modes!r}"
            )
        if name == "hadamard" or name == "h":
            # 2x2 Hadamard on modes 0 and 1, identity on any further modes
            h2 = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
            if n_modes == 2:
                return h2
            mat = np.eye(n_modes, dtype=complex)
            mat[:2, :2] = h2
            return mat
        elif name == "dft" or name == "fourier":
            # Discrete Fourier Transform matrix (multi-mode beam splitter)
            j = np.arange(n_modes)
            k = j.reshape((n_modes, 1))
            m = np.exp(-2j * np.pi * j * k / n_modes)
            return (1.0 / np.sqrt(n_modes)) * m
        elif name == "random" or name == "haar":
            # Haar-random unitary via QR
            h = np.random.randn(n_modes, n_modes) + 1j * np.random.randn(n_modes, n_modes)
            q, r = np.linalg.qr(h)
            d = np.diagonal(r)
            ph = d / np.abs(d)
            return q * ph

    # Otherwise assume nested list of numbers
    try:
        return np.array(u_raw, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not read the unitary as a nested list of numbers: {exc}") from exc


def _check_list(value: Any, name: str) -> list[Any]:
    """Return ``value`` as a list, raising ``TypeError`` when it is not a JSON array."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list, got {value!r}")
    return list(value)


class PhotonicRouterMCPServer:
    """FastMCP stdio server exposing optical circuit compilation, routing, and simulation tools."""

    def __init__(self):
        self.loss_analyzer = CircuitLossAnalyzer()

    def decompose_unitary(
        self,
        unitary: Any,
        mesh_type: str = "clements_rectangular",
        n_modes: int = 4,
    ) -> dict[str, Any]:
        """Compile a unitary matrix into a physical Clements or Reck interferometer mesh."""
        mesh_names = [mesh.value for mesh in CircuitMeshType]
        if mesh_type not in mesh_names:
            raise ValueError(
                f"Unknown mesh_type {mesh_type!r}: expected one of {', '.join(mesh_names)}"
            )
        u_mat = _parse_unitary(unitary, n_modes=n_modes)

        if mesh_type == CircuitMeshType.RECK_TRIANGULAR:
            res = reck_decompose(u_mat)
        else:
            res = clements_decompose(u_mat)

        return {
            "mesh_type": mesh_type,
            "num_modes": res.num_modes,
            "num_mzis": res.num_mzis,
            "optical_depth": res.optical_depth,
            "reconstruction_error": round(res.reconstruction_error, 12),
            "unitary_fidelity": round(res.unitary_fidelity, 8),
            "terminal_phases_rad": [round(p, 4) for p in res.diagonal_phases],
            "mzi_configurations": [mzi.model_dump() for mzi in res.mzis],
        }

    def simulate_fock_state(
        self,
        unitary: Any,
        input_state: list[int],
        n_modes: int = 4,
    ) -> dict[str, Any]:
        """Simulate multi-photon Fock state interference through a unitary optical circuit."""
        u_mat = _parse_unitary(unitary, n_modes=n_modes)
        sim = FockStateSimulator(u_mat)
        res = sim.simulate(tuple(_check_list(input_state, "input_state")))
        return res.model_dump()

    def route_dual_rail_waveguides(
        self,
        qubit_modes: list[list[int]],
        defects: list[list[int]] | None = None,
        grid_width: int = 25,
        grid_height: int = 12,
    ) -> dict[str, Any]:
        """Topologically route dual-rail photonic paths through a 2D mesh avoiding defects."""
        qubits = []
        for idx, modes in enumerate(_check_list(qubit_modes, "qubit_modes")):
            if not isinstance(modes, (list, tuple)) or len(modes) != 2:
                raise ValueError(f"Each qubit needs a [mode_0, mode_1] pair, got {modes!r}")
            for mode in modes:
                if isinstance(mode, bool) or not isinstance(mode, int):
                    raise TypeError(f"Each qubit mode must be an integer, got {modes!r}")
            qubits.append(DualRailQubit(qubit_id=f"q{idx}", mode_0=modes[0], mode_1=modes[1]))
        defect_list = [] if defects is None else _check_list(defects, "defects")
        defect_tuples = {_check_defect(d) for d in defect_list}
        router = TopologicalWaveguideRouter(
            grid_width=grid_width,
            grid_height=grid_height,
            defects=defect_tuples,
        )
        res = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=grid_width - 1)
        return res.model_dump()

    def simulate_hom_interference(self, phase_points: int = 30) -> dict[str, Any]:
        """Simulate two-photon Hong-Ou-Mandel quantum interference dip."""
        return simulate_hom_dip(phase_points=phase_points)

    def analyze_circuit_loss(
        self,
        unitary: Any,
        n_modes: int = 4,
        mc_samples: int = 40,
        mzi_loss_db: float = 0.25,
        prop_loss_db_per_cm: float = 1.5,
    ) -> dict[str, Any]:
        """Analyze physical loss, thermal phase fluctuations, and quantum fidelity."""
        u_mat = _parse_unitary(unitary, n_modes=n_modes)
        model = LossModel(
            mzi_insertion_loss_db=mzi_loss_db,
            propagation_loss_db_per_cm=prop_loss_db_per_cm,
        )
        analyzer = CircuitLossAnalyzer(loss_model=model)
        res = analyzer.analyze_tolerance_and_fidelity(u_mat, num_mc_samples=mc_samples)
        return res.model_dump()

    def export_circuit(
        self,
        unitary: Any,
        n_modes: int = 4,
        export_format: str = "json",
    ) -> dict[str, Any]:
        """Export compiled optical circuit to JSON, ASCII diagram, or PIC netlist."""
        if export_format not in EXPORT_FORMATS:
            raise ValueError(
                f"Unknown export_format {export_format!r}: "
                f"expected one of {', '.join(EXPORT_FORMATS)}"
            )
        u_mat = _parse_unitary(unitary, n_modes=n_modes)
        decomp = clements_decompose(u_mat)

        if export_format == "ascii":
            return {"ascii_diagram": render_ascii_mesh(decomp)}
        elif export_format == "netlist":
            return {"pic_netlist": export_pic_netlist(decomp)}
        else:
            return export_photonic_json(decomp)


class _MethodNotFound(Exception):
    """Raised for a JSON-RPC method name the server does not provide."""


def _dispatch(server: PhotonicRouterMCPServer, method: Any, params: dict[str, Any]) -> Any:
    """Call the tool named by ``method`` with its JSON-RPC ``params``."""
    if method == "decompose_unitary":
        return server.decompose_unitary(
            params.get("unitary", "dft"),
            mesh_type=params.get("mesh_type", "clements_rectangular"),
            n_modes=params.get("n_modes", 4),
        )
    if method == "simulate_fock_state":
        return server.simulate_fock_state(
            params.get("unitary", "hadamard"),
            input_state=params.get("input_state", [1, 1]),
            n_modes=params.get("n_modes", 2),
        )
    if method == "route_dual_rail_waveguides":
        return server.route_dual_rail_waveguides(
            qubit_modes=params.get("qubit_modes", [[0, 1]]),
            defects=params.get("defects", []),
            grid_width=params.get("grid_width", 25),
            grid_height=params.get("grid_height", 12),
        )
    if method == "simulate_hom_interference":
        return server.simulate_hom_interference(phase_points=params.get("phase_points", 30))
    if method == "analyze_circuit_loss":
        return server.analyze_circuit_loss(
            params.get("unitary", "dft"),
            n_modes=params.get("n_modes", 4),
            mc_samples=params.get("mc_samples", 30),
            mzi_loss_db=params.get("mzi_loss_db", 0.25),
            prop_loss_db_per_cm=params.get("prop_loss_db_per_cm", 1.5),
        )
    if method == "export_circuit":
        return server.export_circuit(
            params.get("unitary", "dft"),
            n_modes=params.get("n_modes", 4),
            export_format=params.get("export_format", "json"),
        )
    raise _MethodNotFound(f"Unknown method {method}")


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 error response."""
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_request_line(server: PhotonicRouterMCPServer, line: str) -> dict[str, Any] | None:
    """Answer one JSON-RPC 2.0 request line with a result or a JSON-RPC error object.

    Errors carry the request ``id`` so a client can match them to its call, and use the
    standard codes: -32700 parse error, -32600 invalid request, -32601 unknown method,
    -32602 invalid params (including a rejected matrix or grid) and -32603 internal error.
    A request object without an ``id`` member is a notification: it is run, but the server
    must not reply to it, so ``None`` is returned whether it succeeded or failed.
    """
    try:
        req = json.loads(line)
    except json.JSONDecodeError as exc:
        return _error(None, -32700, f"Parse error: {exc}")
    if not isinstance(req, dict):
        return _error(None, -32600, "Invalid Request: expected a JSON object")

    reply = _answer(server, req)
    return reply if "id" in req else None


def _answer(server: PhotonicRouterMCPServer, req: dict[str, Any]) -> dict[str, Any]:
    """Run one parsed request object and build its result or error reply."""
    req_id = req.get("id")
    params = req.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _error(req_id, -32602, "Invalid params: expected a JSON object of named params")

    try:
        res = _dispatch(server, req.get("method"), params)
    except _MethodNotFound as exc:
        return _error(req_id, -32601, str(exc))
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return _error(req_id, -32602, str(exc))
    except Exception as exc:  # noqa: BLE001
        return _error(req_id, -32603, str(exc))
    return {"jsonrpc": "2.0", "id": req_id, "result": res}


def run_stdio_server():
    """Stdio JSON-RPC loop handling FastMCP tool calls."""
    server = PhotonicRouterMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        reply = handle_request_line(server, line)
        if reply is None:
            continue
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
