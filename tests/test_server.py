"""Tests for FastMCP stdio server tools."""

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
