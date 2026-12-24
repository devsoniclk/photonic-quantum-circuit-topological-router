# Photonic Quantum Circuit Topological Router & Compiler

[![CI](https://github.com/devsoniclk/photonic-quantum-circuit-topological-router/actions/workflows/ci.yml/badge.svg)](https://github.com/devsoniclk/photonic-quantum-circuit-topological-router/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Architecture: Clements & Reck](https://img.shields.io/badge/optics-Clements_%26_Reck-magenta.svg)](#)

A high-performance linear optical quantum computing compiler, topological waveguide router, and multi-photon Fock state simulator. Decomposes arbitrary unitary operators $U \in U(N)$ into planar Mach-Zehnder Interferometer (MZI) meshes, performs defect-tolerant waveguide routing with optical delay-line balancing, and simulates quantum interference dynamics using matrix permanents.

---

## Key Features

- **Universal Unitary Decomposition**:
  - **Clements Rectangular Mesh**: Decomposes $N \times N$ unitary matrices into $N(N-1)/2$ MZIs with optimal optical depth $N$, minimizing insertion loss.
  - **Reck Triangular Mesh**: Decomposes $N \times N$ unitary matrices into $N(N-1)/2$ MZIs with optical depth $2N-3$.
  - Precision verified: machine-precision matrix reconstruction error ($\|U - U_{\text{rec}}\|_F < 10^{-10}$).
- **Topological Waveguide Routing**:
  - 2D grid/lattice routing for dual-rail encoded photonic qubits.
  - Defect avoidance bypassing non-functional resonators, dead phase shifters, or cracked waveguides.
  - **Optical Delay Matching**: Automatically inserts serpentine delay lines to equalize optical path lengths, maintaining Hong-Ou-Mandel indistinguishability ($V \ge 0.99$).
- **Multi-Photon Fock State Simulator**:
  - Ryser's algorithm with Gray code ordering ($O(n \cdot 2^n)$) for computing matrix permanents.
  - Exact output Fock state transition amplitudes $\langle \mathbf{m} | U | \mathbf{n} \rangle = \frac{\text{Perm}(U_{st})}{\sqrt{\prod n_i! \prod m_j!}}$.
  - Hong-Ou-Mandel (HOM) two-photon quantum interference dip curve simulation.
- **Hardware Imperfection & Tolerance Modeling**:
  - Waveguide propagation loss ($\text{dB/cm}$), 90-degree bending loss, and MZI insertion loss.
  - Monte Carlo tolerance analysis for thermal/electrical phase jitter $\delta\theta, \delta\phi \sim \mathcal{N}(0, \sigma_\phi^2)$ and directional coupler split-ratio deviations $\delta R$.
- **Silicon Photonics PIC Netlist & Visualizer**:
  - Generates Silicon Photonics Photonic Integrated Circuit (PIC) netlists with $(x, y)$ micrometer cell coordinates.
  - ASCII/Unicode schematic mesh renderer.
- **FastMCP JSON-RPC 2.0 stdio Server**:
  - Native MCP tools exposing decomposition, routing, Fock simulation, and tolerance analysis for AI agent swarms.
- **Interactive Rich CLI**:
  - Full-featured command-line interface (`photonic-router`).

---

## Installation

Using `uv` (recommended):
```bash
uv pip install "git+https://github.com/devsoniclk/photonic-quantum-circuit-topological-router.git"
```

Or using standard `pip`:
```bash
pip install "git+https://github.com/devsoniclk/photonic-quantum-circuit-topological-router.git"
```

For development:
```bash
git clone https://github.com/devsoniclk/photonic-quantum-circuit-topological-router.git
cd photonic-quantum-circuit-topological-router
uv sync --all-extras --dev
```

---

## Quick Start (Python API)

### 1. Clements Rectangular Unitary Decomposition
```python
import numpy as np
from photonic_quantum_router.clements import clements_decompose
from photonic_quantum_router.export import render_ascii_mesh

# 4-mode Discrete Fourier Transform (multiport beam splitter)
j = np.arange(4)
k = j.reshape((4, 1))
dft = (1.0 / np.sqrt(4)) * np.exp(-2j * np.pi * j * k / 4)

result = clements_decompose(dft)
print(f"Modes: {result.num_modes}")
print(f"Physical MZIs: {result.num_mzis}")
print(f"Optical Depth: {result.optical_depth}")
print(f"Reconstruction Error: {result.reconstruction_error:.2e}")
print(f"Unitary Fidelity: {result.unitary_fidelity:.8f}")

# Render ASCII circuit diagram
print(render_ascii_mesh(result))
```

### 2. Multi-Photon Fock State Simulation (Hong-Ou-Mandel Effect)
```python
import numpy as np
from photonic_quantum_router.fock_simulator import FockStateSimulator

# 50:50 Beam Splitter
bs = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
sim = FockStateSimulator(bs)

# Inject |1, 1> (one photon into each mode)
output = sim.simulate((1, 1))
print("Output Probabilities:")
for state, prob in output.probabilities.items():
    print(f"  {state}: {prob:.4f}")
# Output:
#   |2,0>: 0.5000
#   |0,2>: 0.5000
# |1,1> is not listed: two photon interference cancels it (the HOM dip),
# and simulate() only returns states with nonzero probability.
```

### 3. Topological Waveguide Routing with Defect Avoidance
```python
from photonic_quantum_router.models import DualRailQubit
from photonic_quantum_router.topological_router import TopologicalWaveguideRouter

router = TopologicalWaveguideRouter(grid_width=25, grid_height=12)

# Mark damaged lattice coordinates
router.add_defect(8, 2)
router.add_defect(8, 3)

qubits = [DualRailQubit(qubit_id="q0", mode_0=2, mode_1=3)]
routing = router.route_dual_rail_qubits(qubits, start_x=0, goal_x=24)

print(f"Success: {routing.success}")
print(f"Max Delay Skew: {routing.max_delay_skew_ps:.4f} ps")
print(f"HOM Indistinguishability: {routing.hom_indistinguishability:.4f}")
```

---

## CLI Usage

```bash
# Decompose a 4x4 unitary into Clements mesh with ASCII schematic
photonic-router decompose --matrix dft --modes 4 --mesh clements --ascii-draw

# Simulate 2-photon bunching through a Hadamard gate
photonic-router simulate-fock --matrix hadamard --modes 2 --input-photons 1,1

# Route dual-rail qubits over a defective 2D PIC lattice
photonic-router route --qubits 2 --width 30 --height 14 --defects "5,2;10,4;15,3"

# Simulate Hong-Ou-Mandel interference dip
photonic-router hom-dip --points 40

# Monte Carlo hardware loss and tolerance analysis
photonic-router analyze-loss --matrix dft --modes 4 --samples 50

# Run FastMCP JSON-RPC stdio tool execution server
photonic-router serve
```

---

## Mathematical Formalism

### 1. Clements Decomposition
Every discrete unitary matrix $U \in U(N)$ can be factored into a rectangular planar mesh:
$$U = D \left( \prod_{k=1}^{N(N-1)/2} T_{m_k, n_k}(\theta_k, \phi_k) \right)$$
where $D = \text{diag}(e^{i\alpha_1}, \dots, e^{i\alpha_N})$ represents terminal single-mode phase shifters, and each transfer matrix block $T_{m, n}(\theta, \phi)$ acts on adjacent spatial modes $(m, n)$:
$$T_{m, n}(\theta, \phi) = \begin{pmatrix} e^{i\phi}\cos\theta & -\sin\theta \\ e^{i\phi}\sin\theta & \cos\theta \end{pmatrix}$$

### 2. Matrix Permanent & Quantum Transition Amplitudes
For an $N$-mode linear optical network described by unitary $U$, the transition amplitude from input Fock state $|\mathbf{n}\rangle = |n_1, \dots, n_N\rangle$ to output state $|\mathbf{m}\rangle = |m_1, \dots, m_N\rangle$ is:
$$\langle \mathbf{m} | U | \mathbf{n} \rangle = \frac{\text{Perm}(U_{st})}{\sqrt{\prod_{i=1}^N n_i! \prod_{j=1}^N m_j!}}$$
where $U_{st}$ is the submatrix obtained by repeating row $i$ $m_i$ times and column $j$ $n_j$ times. Computed via Ryser's formula:
$$\text{Perm}(A) = (-1)^n \sum_{S \subseteq \{1,\dots,n\}} (-1)^{|S|} \prod_{i=1}^n \sum_{j \in S} A_{ij}$$

---

## References

1. **Clements, W. R., Humphreys, P. C., Metcalf, B. J., Kolthammer, W. S., & Walmsley, I. A.** (2016). *Optimal design for universal multiport interferometers*. Optica, 3(12), 1460-1466.
2. **Reck, M., Zeilinger, A., Bernstein, H. J., & Bertani, P.** (1994). *Experimental realization of any discrete unitary operator*. Physical Review Letters, 73(1), 58.
3. **Hong, C. K., Ou, Z. Y., & Mandel, L.** (1987). *Measurement of subpicosecond time intervals between two photons by interference*. Physical Review Letters, 59(18), 2044.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

**Author**: Lakshitha Dananjaya ([@devsoniclk](https://github.com/devsoniclk))
**Co-Author**: OpenBot `<335604065+openbotgit[bot]@users.noreply.github.com>`

## Tests

```bash
python3 -m pytest
```
