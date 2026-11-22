"""Example: Simulating Hong-Ou-Mandel quantum interference and photon bunching."""

import numpy as np

from photonic_quantum_router.fock_simulator import (
    FockStateSimulator,
    simulate_hom_dip,
)


def main():
    print("=== Hong-Ou-Mandel 2-Photon Quantum Interference Simulation ===")
    bs_50_50 = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
    sim = FockStateSimulator(bs_50_50)

    res = sim.simulate((1, 1))
    print("Input State: |1, 1> (one photon in mode 0, one in mode 1)")
    print("Output State Probabilities:")
    for state, prob in res.probabilities.items():
        print(f"  {state}: {prob:.4f}")

    print("\nSimulating continuous phase dip curve...")
    dip = simulate_hom_dip(phase_points=20)
    print(f"Calculated HOM Visibility: {dip['hom_visibility']:.4f}")
    print(f"Coincidence Minimum: {dip['dip_minimum_prob']:.6f}")


if __name__ == "__main__":
    main()
