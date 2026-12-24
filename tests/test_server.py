"""Tests for FastMCP stdio server tools."""

import pytest

from photonic_quantum_router.server import PhotonicRouterMCPServer


def test_server_decompose_clements():
    server = PhotonicRouterMCPServer()
    res = server.decompose_unitary(unitary="hadamard", mesh_type="clements_rectangular", n_modes=2)
    assert res["num_modes"] == 2
    assert res["num_mzis"] == 1
    assert res["reconstruction_error"] < 1e-10
    assert res["unitary_fidelity"] >= 0.999999


def test_server_decompose_reck():
    server = PhotonicRouterMCPServer()
    res = server.decompose_unitary(unitary="dft", mesh_type="reck_triangular", n_modes=3)
    assert res["num_modes"] == 3
    assert res["num_mzis"] == 3
    assert res["reconstruction_error"] < 1e-10


def test_server_simulate_fock():
    server = PhotonicRouterMCPServer()
    res = server.simulate_fock_state(unitary="hadamard", input_state=[1, 1], n_modes=2)
    assert res["num_photons"] == 2
    assert res["probabilities"].get("|1,1>", 0.0) == 0.0
    assert res["probabilities"].get("|2,0>", 0.0) == 0.5


def test_server_route_waveguides():
    server = PhotonicRouterMCPServer()
    res = server.route_dual_rail_waveguides(
        qubit_modes=[[1, 2]],
        defects=[[5, 1]],
        grid_width=15,
        grid_height=8,
    )
    assert res["success"] is True
    assert res["routed_qubits_count"] == 1


def test_server_simulate_hom():
    server = PhotonicRouterMCPServer()
    res = server.simulate_hom_interference(phase_points=20)
    assert res["hom_visibility"] >= 0.9


def test_server_analyze_loss():
    server = PhotonicRouterMCPServer()
    res = server.analyze_circuit_loss(unitary="hadamard", n_modes=2, mc_samples=20)
    assert res["ideal_fidelity"] >= 0.999
    assert res["mean_fidelity"] > 0.95


def test_server_export_circuit():
    server = PhotonicRouterMCPServer()
    res_json = server.export_circuit(unitary="hadamard", n_modes=2, export_format="json")
    assert "schema" in res_json

    res_ascii = server.export_circuit(unitary="hadamard", n_modes=2, export_format="ascii")
    assert "ascii_diagram" in res_ascii

    res_netlist = server.export_circuit(unitary="hadamard", n_modes=2, export_format="netlist")
    assert "pic_netlist" in res_netlist


def _run_stdio(monkeypatch, capsys, *lines: str) -> list[dict]:
    import io
    import json

    from photonic_quantum_router.server import run_stdio_server

    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(lines) + "\n"))
    run_stdio_server()
    return [json.loads(out) for out in capsys.readouterr().out.splitlines()]


def test_stdio_errors_are_json_rpc_error_objects_with_the_request_id(monkeypatch, capsys):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 1, "method": "no_such_tool"}',
        '{"jsonrpc": "2.0", "id": 2, "method": "decompose_unitary",'
        ' "params": {"unitary": [[1, 2], [3, 4]]}}',
        "not json",
        "[1, 2]",
        '{"jsonrpc": "2.0", "id": 5, "method": "simulate_hom_interference",'
        ' "params": {"phase_points": 3}}',
    )

    assert [r["id"] for r in replies] == [1, 2, None, None, 5]
    assert [r.get("error", {}).get("code") for r in replies] == [
        -32601,
        -32602,
        -32700,
        -32600,
        None,
    ]
    assert "result" not in replies[0]
    assert "not unitary" in replies[1]["error"]["message"]
    assert replies[4]["result"]["hom_visibility"] >= 0.9


def test_stdio_analyze_loss_uses_the_requested_loss_figures(monkeypatch, capsys):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 1, "method": "analyze_circuit_loss", "params":'
        ' {"unitary": "dft", "n_modes": 4, "mc_samples": 2,'
        ' "mzi_loss_db": 3.0, "prop_loss_db_per_cm": 0.0}}',
    )

    # Four mesh columns of 3 dB MZIs and no propagation loss.
    assert replies[0]["result"]["total_insertion_loss_db"] == 12.0


def test_stdio_rejects_negative_photon_counts(monkeypatch, capsys):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 7, "method": "simulate_fock_state",'
        ' "params": {"unitary": "hadamard", "n_modes": 2, "input_state": [1, -1]}}',
    )

    assert "result" not in replies[0]
    assert replies[0]["id"] == 7
    assert replies[0]["error"]["code"] == -32602
    assert "must not be negative" in replies[0]["error"]["message"]


def test_stdio_names_the_known_unitaries_for_an_unknown_one(monkeypatch, capsys):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 3, "method": "decompose_unitary",'
        ' "params": {"unitary": "hadamrd", "n_modes": 2}}',
    )

    assert replies[0]["id"] == 3
    assert replies[0]["error"]["code"] == -32602
    message = replies[0]["error"]["message"]
    assert "Unknown unitary 'hadamrd'" in message
    assert "hadamard" in message and "dft" in message


def test_stdio_does_not_answer_notifications(monkeypatch, capsys):
    """JSON-RPC 2.0: a request without an id is a notification and gets no reply."""
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "method": "simulate_hom_interference", "params": {"phase_points": 3}}',
        '{"jsonrpc": "2.0", "method": "no_such_tool"}',
        '{"jsonrpc": "2.0", "method": "decompose_unitary", "params": [1, 2]}',
        '{"jsonrpc": "2.0", "id": 4, "method": "simulate_hom_interference",'
        ' "params": {"phase_points": 3}}',
        '{"jsonrpc": "2.0", "id": null, "method": "no_such_tool"}',
    )

    assert [r["id"] for r in replies] == [4, None]
    assert "result" in replies[0]
    assert replies[1]["error"]["code"] == -32601


def test_stdio_rejects_unknown_mesh_types_and_export_formats(monkeypatch, capsys):
    """An unknown choice must not silently fall back to a Clements mesh or JSON export."""
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 1, "method": "decompose_unitary",'
        ' "params": {"unitary": "dft", "n_modes": 3, "mesh_type": "reck"}}',
        '{"jsonrpc": "2.0", "id": 2, "method": "export_circuit",'
        ' "params": {"unitary": "dft", "n_modes": 3, "export_format": "qasm"}}',
    )

    assert [r.get("error", {}).get("code") for r in replies] == [-32602, -32602]
    assert "Unknown mesh_type 'reck'" in replies[0]["error"]["message"]
    assert "reck_triangular" in replies[0]["error"]["message"]
    assert "Unknown export_format 'qasm'" in replies[1]["error"]["message"]
    assert "netlist" in replies[1]["error"]["message"]


@pytest.mark.parametrize(
    "params",
    [
        '{"defects": [[1.5, 0]]}',
        '{"defects": [[3, 0, 9]]}',
        '{"defects": [[true, 0]]}',
        '{"qubit_modes": [[0, 1, 2]]}',
    ],
)
def test_stdio_rejects_malformed_route_entries(monkeypatch, capsys, params):
    """A defect or qubit entry that is not an integer pair must not be dropped or truncated."""
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 4, "method": "route_dual_rail_waveguides",'
        f' "params": {params}}}',
    )

    assert replies[0]["id"] == 4
    assert replies[0]["error"]["code"] == -32602


@pytest.mark.parametrize(
    "size", ['"grid_width": "25"', '"grid_height": "12"', '"grid_width": null']
)
def test_stdio_names_a_grid_size_that_is_not_an_integer(monkeypatch, capsys, size):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 5, "method": "route_dual_rail_waveguides",'
        f' "params": {{{size}}}}}',
    )

    assert replies[0]["error"]["code"] == -32602
    assert "must be an integer" in replies[0]["error"]["message"]


@pytest.mark.parametrize(
    "method, params",
    [
        ("simulate_hom_interference", '{"phase_points": "30"}'),
        ("analyze_circuit_loss", '{"unitary": "hadamard", "n_modes": 2, "mc_samples": "3"}'),
    ],
)
def test_stdio_names_a_sample_count_that_is_not_an_integer(monkeypatch, capsys, method, params):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        f'{{"jsonrpc": "2.0", "id": 6, "method": "{method}", "params": {params}}}',
    )

    assert replies[0]["error"]["code"] == -32602
    assert "must be an integer" in replies[0]["error"]["message"]


@pytest.mark.parametrize(
    "method, params, name",
    [
        ("route_dual_rail_waveguides", '{"qubit_modes": "01"}', "qubit_modes"),
        ("route_dual_rail_waveguides", '{"qubit_modes": null}', "qubit_modes"),
        ("route_dual_rail_waveguides", '{"defects": "5,2"}', "defects"),
        ("route_dual_rail_waveguides", '{"defects": 5}', "defects"),
        ("simulate_fock_state", '{"input_state": 5}', "input_state"),
        ("simulate_fock_state", '{"input_state": "11"}', "input_state"),
    ],
)
def test_stdio_names_a_list_param_that_is_not_a_list(monkeypatch, capsys, method, params, name):
    """A string must not be read one character at a time as if it were a list."""
    replies = _run_stdio(
        monkeypatch,
        capsys,
        f'{{"jsonrpc": "2.0", "id": 7, "method": "{method}", "params": {params}}}',
    )

    assert replies[0]["error"]["code"] == -32602
    assert f"{name} must be a list" in replies[0]["error"]["message"]


def test_stdio_rejects_a_defect_that_is_an_object(monkeypatch, capsys):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 8, "method": "route_dual_rail_waveguides",'
        ' "params": {"defects": [{"x": 1, "y": 2}]}}',
    )

    assert replies[0]["error"]["code"] == -32602
    assert "Each defect must be an (x, y) pair" in replies[0]["error"]["message"]


@pytest.mark.parametrize("modes", ["[0.5, 1]", '["0", "1"]', "[true, 2]"])
def test_stdio_rejects_qubit_modes_that_are_not_integers(monkeypatch, capsys, modes):
    """true must not be read as mode 1, and a string must not be coerced to a mode."""
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 9, "method": "route_dual_rail_waveguides",'
        f' "params": {{"qubit_modes": [{modes}]}}}}',
    )

    assert replies[0]["error"]["code"] == -32602
    assert "Each qubit mode must be an integer" in replies[0]["error"]["message"]


@pytest.mark.parametrize("unitary", ['[[1, 0], [0, "x"]]', "[[1, 0], [0]]", '{"a": 1}'])
def test_stdio_says_when_a_unitary_is_not_a_matrix_of_numbers(monkeypatch, capsys, unitary):
    replies = _run_stdio(
        monkeypatch,
        capsys,
        '{"jsonrpc": "2.0", "id": 10, "method": "decompose_unitary",'
        f' "params": {{"unitary": {unitary}}}}}',
    )

    assert replies[0]["error"]["code"] == -32602
    assert "nested list of numbers" in replies[0]["error"]["message"]
