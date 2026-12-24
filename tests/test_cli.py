"""Tests for Click/Rich CLI commands."""

import pytest
from click.testing import CliRunner

from photonic_quantum_router.cli import cli


def test_cli_version():
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_decompose_clements():
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["decompose", "--matrix", "hadamard", "--modes", "2", "--mesh", "clements", "--ascii-draw"],
    )
    assert result.exit_code == 0
    assert "Modes (N)" in result.output
    assert "Clements" in result.output
    assert "Rectangular" in result.output


def test_cli_decompose_reck():
    runner = CliRunner()
    result = runner.invoke(cli, ["decompose", "--matrix", "dft", "--modes", "3", "--mesh", "reck"])
    assert result.exit_code == 0
    assert "Reck" in result.output
    assert "Triangular" in result.output


def test_cli_simulate_fock():
    runner = CliRunner()
    result = runner.invoke(
        cli, ["simulate-fock", "--matrix", "hadamard", "--modes", "2", "--input-photons", "1,1"]
    )
    assert result.exit_code == 0
    assert "Output Fock State Distribution" in result.output


def test_cli_route():
    runner = CliRunner()
    result = runner.invoke(
        cli, ["route", "--qubits", "1", "--width", "15", "--height", "8", "--defects", "5,1"]
    )
    assert result.exit_code == 0
    assert "Topological Routing Summary" in result.output
    assert "Route Success" in result.output


def test_cli_hom_dip():
    runner = CliRunner()
    result = runner.invoke(cli, ["hom-dip", "--points", "10"])
    assert result.exit_code == 0
    assert "Hong-Ou-Mandel Visibility" in result.output


def test_cli_analyze_loss():
    runner = CliRunner()
    result = runner.invoke(
        cli, ["analyze-loss", "--matrix", "hadamard", "--modes", "2", "--samples", "15"]
    )
    assert result.exit_code == 0
    assert "Hardware Tolerance Analysis" in result.output


def test_cli_route_reports_qubits_that_do_not_fit():
    runner = CliRunner()
    result = runner.invoke(cli, ["route", "--qubits", "4", "--width", "10", "--height", "6"])
    assert result.exit_code == 2
    assert "outside the grid rows" in result.output


@pytest.mark.parametrize("photons", ["1,-1", "1,x", "1"])
def test_cli_simulate_fock_rejects_invalid_input_photons(photons):
    runner = CliRunner()
    result = runner.invoke(
        cli, ["simulate-fock", "--matrix", "hadamard", "--modes", "2", "--input-photons", photons]
    )
    assert result.exit_code == 2
    assert "--input-photons" in result.output
    assert "|0,0>" not in result.output


@pytest.mark.parametrize(
    ("command", "args", "message"),
    [
        ("decompose", ["--matrix", "dtf"], "Unknown unitary 'dtf'"),
        ("analyze-loss", ["--matrix", "fourrier"], "Unknown unitary 'fourrier'"),
        ("simulate-fock", ["--matrix", "hadamard", "--modes", "1", "-i", "1"], "at least 2"),
        ("decompose", ["--matrix", "dft", "--modes", "0"], "at least 1"),
    ],
)
def test_cli_reports_bad_matrix_choices_as_usage_errors(command, args, message):
    result = CliRunner().invoke(cli, [command, *args])
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize("defects", ["5,2;7 3", "5,2;x,4", "1,2,3"])
def test_cli_route_rejects_malformed_defects(defects):
    result = CliRunner().invoke(cli, ["route", "--defects", defects])
    assert result.exit_code == 2
    assert "--defects" in result.output


def test_cli_route_accepts_a_trailing_semicolon_and_no_defects():
    for defects in ["5,2;", ""]:
        result = CliRunner().invoke(cli, ["route", "--defects", defects])
        assert result.exit_code == 0, result.output


@pytest.mark.parametrize("args", [["analyze-loss", "--samples", "0"], ["hom-dip", "--points", "0"]])
def test_cli_rejects_empty_sample_counts(args):
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2
    assert "Invalid value" in result.output


@pytest.mark.parametrize("qubits", ["-2", "0"])
def test_cli_route_rejects_qubit_counts_below_one(qubits):
    result = CliRunner().invoke(cli, ["route", "--qubits", qubits])
    assert result.exit_code == 2
    assert "--qubits" in result.output
    assert "Route Success" not in result.output
