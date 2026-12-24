"""Performance and scalability benchmarks for Clements decomposition and Fock simulation."""

import time

import numpy as np

from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.fock_simulator import FockStateSimulator


def random_unitary(n: int) -> np.ndarray:
    h = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    q, r = np.linalg.qr(h)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph


def benchmark_clements():
    print("--- Clements Decomposition Scalability Benchmark ---")
    for n in [4, 8, 16, 24, 32]:
        u = random_unitary(n)
        start = time.perf_counter()
        res = clements_decompose(u)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        print(
            f"Modes: {n:2d} | MZIs: {res.num_mzis:4d} | Depth: {res.optical_depth:2d} | "
            f"Time: {elapsed_ms:8.2f} ms | Reconstruction Error: {res.reconstruction_error:.2e}"
        )


def benchmark_fock():
    print("\n--- Multi-Photon Fock State Simulation Benchmark ---")
    for n_photons in [2, 3, 4]:
        modes = 4
        u = random_unitary(modes)
        sim = FockStateSimulator(u)
        input_state = tuple([1] * n_photons + [0] * (modes - n_photons))
        start = time.perf_counter()
        res = sim.simulate(input_state)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        print(
            f"Photons: {n_photons} | Modes: {modes} | Output States: {len(res.probabilities):3d} | "
            f"Time: {elapsed_ms:8.2f} ms"
        )


if __name__ == "__main__":
    benchmark_clements()
    benchmark_fock()
