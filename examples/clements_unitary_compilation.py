"""Example: Compiling a 4-mode Discrete Fourier Transform unitary into Clements rectangular mesh."""

import numpy as np

from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.export import export_pic_netlist, render_ascii_mesh


def main():
    print("=== Compiling 4-mode DFT Unitary into Clements Rectangular Mesh ===")
    n = 4
    j = np.arange(n)
    k = j.reshape((n, 1))
    dft = (1.0 / np.sqrt(n)) * np.exp(-2j * np.pi * j * k / n)

    res = clements_decompose(dft)
    print(f"Modes: {res.num_modes}")
    print(f"MZIs count: {res.num_mzis} (N*(N-1)/2 = {n * (n - 1) // 2})")
    print(f"Optical Depth: {res.optical_depth}")
    print(f"Reconstruction Error: {res.reconstruction_error:.2e}")
    print(f"Unitary Fidelity: {res.unitary_fidelity:.8f}")

    print("\n--- ASCII Schematic Diagram ---")
    print(render_ascii_mesh(res))

    print("\n--- Silicon Photonics PIC Netlist (Preview) ---")
    netlist = export_pic_netlist(res)
    print("\n".join(netlist.splitlines()[:10]))


if __name__ == "__main__":
    main()
