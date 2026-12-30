# PhysArch-Flow

[![CI](https://github.com/moaminmo/PhysArch-Flow/actions/workflows/ci.yml/badge.svg)](https://github.com/moaminmo/PhysArch-Flow/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/pytorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Official reference implementation and benchmark artifacts for **PhysArch-Flow** (*Cross-Scale Urban Microclimate and Code-Constrained Vector Flow Matching for Energy-Aware Architectural Synthesis*), prepared for submission to ***Building Simulation*** (Tsinghua University Press / Springer Nature).

PhysArch-Flow generates multi-room residential floorplans directly as continuous 2-cell polygonal complexes conditioned on an architectural brief and a 36-sector urban street-canyon field. During unrolled Rectified Flow training, the model evaluates building thermodynamics, EN 17037 daylighting, geometric buildability, and spectral fire-egress connectivity on terminal ODE predictions, merging task gradients via Hierarchical Norm-Preserving Tangent-ConFIG and finishing inference with a 25-step physics-coupled proximal projection prior to EnergyPlus 24.1.0 IDF serialization.

![Qualitative 2x4 comparison on ResPlan](outputs/modal_resplan_v10/floorplan_comparison.png)

## Key Components

| Module | Purpose |
| :--- | :--- |
| [`src/physarch/topology/`](src/physarch/topology/cell_complex.py) | Canonical counter-clockwise 8-vertex 2-cell representation, differentiable shared-wall vs. exterior incidence kernel, and discrete T-junction extraction ($\mathbf{B}_1 \mathbf{B}_2 = \mathbf{0}$). |
| [`src/physarch/urban/`](src/physarch/urban/microclimate.py) | 36-sector urban canyon parameterization (horizon obstruction $\alpha_s$, Sky View Factor, wind pressure $C_p$, UHI offset $\Delta T_{\mathrm{UHI}}$, solar geometry) with circular von Mises edge queries. |
| [`src/physarch/physics/`](src/physarch/physics/thermal_rc.py) | Batched Cholesky solver for a 2-cycle 24 h thermal resistance–capacitance Laplacian $\mathbf{L}_{\mathrm{th}}(\mathbf{X}, \mathbf{U})$, total-bounding-surface BRE split-flux daylight model, and [EnergyPlus 24.1.0 IDF exporter](src/physarch/physics/energyplus_bridge.py). |
| [`src/physarch/constraints/`](src/physarch/constraints/code_compliance.py) | Inward-probe winding-number non-overlap, brief-area/clear-width/aspect-ratio bounds, Manhattan orthogonality, facade exposure, and differentiable Fiedler connectivity $\lambda_2(\mathbf{L}_{\mathrm{egress}})$. |
| [`src/physarch/models/`](src/physarch/models/flow_transformer.py) | 6-layer, 256-dim `CrossScaleFlowTransformer` with cyclic polygon boundary convolutions, AdaLN time modulation, and [ConFIG gradient conflict resolution](src/physarch/models/config_optimizer.py). |
| [`src/physarch/training/`](src/physarch/training/flow_trainer.py) & [`eval/`](src/physarch/eval/metrics.py) | Unrolled Flow Matching trainer, 32-step Heun ODE sampler, 25-step proximal manifold projection, DDPM baseline, and paired Urban Adaptation Gain diagnostics. |

## Installation

```bash
git clone https://github.com/moaminmo/PhysArch-Flow.git
cd PhysArch-Flow
python -m venv .venv
```

Activate the virtual environment and install the package in editable mode:

```bash
# Linux / macOS
source .venv/bin/activate
pip install -e ".[dev]"

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Verify the installation with the unit test suite and linter:

```bash
pytest -v
ruff check src scripts tests
```

## Reproducing Benchmarks and Experiments

### 1. Local Quick Benchmark (Parametric or Held-Out Splits)

Run a local training and evaluation pass (use `--dataset parametric` for offline smoke runs, or `msd` / `resplan` to stream the public HuggingFace corpora):

```bash
python scripts/run_benchmark.py --dataset parametric --max-samples 512 --epochs 20 --output-dir outputs/local_demo
```

### 2. Full-Scale Cloud GPU Training & 12-Method Benchmarks (Modal A10G)

Full 80-epoch training ($N = 3{,}500$ MSD, $N = 5{,}000$ ResPlan), 12-method cross-corpus evaluation (including `GSDiff-Guided`, `Vanilla-FM+Proj`, `PCGrad-PBFM`, and `Std-ConFIG-PBFM`), and the 400-complex BIM/IDF chain-complex audit run on [Modal](https://modal.com/):

```bash
modal run scripts/modal_sota_benchmarks.py --dataset msd
modal run scripts/modal_sota_benchmarks.py --dataset resplan
modal run scripts/modal_topology_audit.py --dataset msd --max-eval 400
modal run scripts/modal_topology_audit.py --dataset resplan --max-eval 400
```

### 3. Multi-Seed Stability, Solver Sweeps, and Paired Canyon Intervention

```bash
modal run scripts/modal_ablations.py --run-mode all --local-dir outputs/ablations_v9
```

### 4. Independent EnergyPlus 24.1.0 Co-Simulation

Runs 24 paired apartment briefs per model through official NREL EnergyPlus 24.1.0 TMY3 weather files (San Francisco 3C, Tampa 2A, Chicago 5A):

```bash
modal run scripts/modal_energyplus.py --artifact-subdir msd_e80_n3500_v9 --dataset msd --climate tampa --num-eval 24 --local-out outputs/energyplus_msd_tampa_v9.json
modal run scripts/modal_energyplus.py --artifact-subdir resplan_e80_n5000_v9 --dataset resplan --climate tampa --num-eval 24 --local-out outputs/energyplus_resplan_tampa_v9.json
```

Regenerate publication figures from the archived JSON outputs under `outputs/`:

```bash
python scripts/make_paper_figures.py
```

## Archived Benchmark Results (`v10` & `v9`)

All summary JSONs, sample EnergyPlus `.idf` exports, and comparison plots from the paper runs are archived in [`outputs/`](outputs/).

### Cross-Dataset 12-Method Benchmark ($N = 400$ held-out complexes each, `v10`)

| Dataset | Method | CVR (%) ↓ | RC EUI [kWh/(m²·day)] ↓ | DH (°C·h) ↓ | Daylight Def. ↓ | $\lambda_2$ ↑ | Egress (%) ↑ | Ortho Err ↓ | Area MAE (m²) ↓ | UAG (%) ↑ ($p$) | Lat. (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MSD | DDPM-Guided | 96.00 | 0.9592 | 371.99 | 0.0078 | 0.0227 | 9.75 | 0.3753 | 1.144 | +2.53 (0.092) | 66.31 |
| MSD | GSDiff-Guided | 98.25 | 1.0173 | 383.98 | 0.0040 | 0.0151 | 4.25 | 0.2840 | 2.528 | +2.52 (0.092) | 59.93 |
| MSD | Vanilla-FM | 99.25 | 0.9757 | 379.83 | 0.0048 | 0.0115 | 3.00 | 0.3907 | 2.039 | +2.25 (0.111) | 16.51 |
| MSD | Vanilla-FM+Proj | 26.25 | 0.9187 | 355.83 | 0.0160 | 0.1730 | 82.00 | 0.1944 | 2.249 | +3.85 (0.018) | 46.30 |
| MSD | PostHoc-Guided | 62.25 | 0.9693 | 364.23 | 0.0099 | 0.1126 | 50.25 | 0.2126 | 3.320 | +5.41 (0.002) | 34.63 |
| MSD | Weighted-RawODE | 35.00 | 0.6748 | 285.77 | 0.0770 | 0.4036 | 90.75 | 0.1409 | 2.958 | +6.24 (0.001) | 16.41 |
| MSD | Weighted-PBFM | **0.00** | 0.6319 | 268.30 | 0.1284 | **0.5638** | **100.00** | **0.0917** | **1.978** | +6.83 ($3.9\times 10^{-4}$) | 46.46 |
| MSD | PCGrad-PBFM | 0.50 | 0.6253 | **261.69** | 0.1548 | 0.5308 | 99.75 | 0.0935 | 3.105 | **+7.68** ($6.1\times 10^{-5}$) | 46.12 |
| MSD | Std-ConFIG-PBFM | 1.25 | 0.7316 | 304.66 | 0.0794 | 0.2857 | 98.75 | 0.2160 | 8.952 | +7.34 ($6.0\times 10^{-7}$) | 46.19 |
| MSD | No-Urban-Ablation | 1.00 | 0.7892 | 317.34 | **0.0696** | 0.3114 | 99.00 | 0.0956 | 2.966 | +2.15 (0.071) | 44.30 |
| MSD | PhysArch-RawODE | 68.25 | 0.5246 | 235.03 | 0.2011 | 0.6363 | 96.50 | 0.1548 | 6.400 | +7.63 ($1.6\times 10^{-4}$) | 16.20 |
| MSD | **PhysArch-Flow (Ours)** | 0.25 | **0.6252** | 262.67 | 0.1594 | 0.5532 | 99.75 | 0.0979 | 3.135 | **+7.68** ($1.1\times 10^{-4}$) | 45.73 |
| ResPlan | DDPM-Guided | 79.50 | 0.6935 | 313.34 | 0.0376 | 0.1882 | 39.50 | 0.1729 | 2.582 | +0.71 (0.392) | 62.93 |
| ResPlan | GSDiff-Guided | 78.75 | 0.7174 | 318.95 | 0.0333 | 0.1594 | 37.75 | 0.1488 | 4.535 | +0.91 (0.357) | 58.69 |
| ResPlan | Vanilla-FM | 98.25 | 0.7202 | 329.07 | 0.0285 | 0.0519 | 13.25 | 0.2547 | 2.877 | +0.54 (0.447) | 16.28 |
| ResPlan | Vanilla-FM+Proj | 10.00 | 0.6890 | 307.35 | 0.0413 | 0.4054 | 94.50 | 0.1397 | 5.250 | +1.31 (0.277) | 45.69 |
| ResPlan | PostHoc-Guided | 63.75 | 0.7352 | 321.32 | 0.0271 | 0.2872 | 64.00 | 0.1623 | 6.527 | +2.31 (0.135) | 34.00 |
| ResPlan | Weighted-RawODE | 44.50 | 0.5792 | 264.36 | 0.0711 | 0.7781 | 89.00 | 0.1259 | 5.152 | +2.27 (0.145) | 16.09 |
| ResPlan | Weighted-PBFM | **0.00** | 0.5300 | 240.18 | 0.1132 | 1.0426 | **100.00** | **0.0775** | 4.258 | +2.48 (0.115) | 45.45 |
| ResPlan | PCGrad-PBFM | **0.00** | 0.4931 | 224.63 | 0.1489 | **1.1473** | **100.00** | 0.0821 | **4.177** | +3.13 (0.049) | 43.86 |
| ResPlan | Std-ConFIG-PBFM | **0.00** | 0.5335 | 244.31 | 0.1009 | 0.9410 | **100.00** | 0.1250 | 7.997 | **+3.94** (0.010) | 44.68 |
| ResPlan | No-Urban-Ablation | **0.00** | 0.5708 | 262.15 | **0.0978** | 0.8065 | **100.00** | 0.0931 | 4.364 | +0.87 (0.292) | 42.30 |
| ResPlan | PhysArch-RawODE | 65.75 | 0.4684 | 215.90 | 0.1661 | 1.1705 | 99.00 | 0.1415 | 6.621 | +3.20 (0.056) | 15.90 |
| ResPlan | **PhysArch-Flow (Ours)** | **0.00** | **0.4809** | **220.27** | 0.1650 | 1.1301 | **100.00** | 0.0915 | 4.615 | +3.18 (0.055) | 43.67 |

![Pareto front and Fiedler connectivity on MSD](outputs/modal_msd_v10/pareto_comparison.png)

### Discrete 2-Cell BIM/IDF Topology Audit ($N = 400$ complexes per corpus, `v10`)

| Dataset | Method | Valid Raw Poly (%) | $\mathbf{B}_1\mathbf{B}_2 = \mathbf{0}$ (%) | IDF Export (%) | Snapped Verts | Shared Int. 1-Cells | Exterior 1-Cells |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MSD | DDPM-Guided | 99.50 | 100.00 | 100.00 | 66.5 | 3.02 | 69.79 |
| MSD | GSDiff-Guided | 99.82 | 100.00 | 100.00 | 66.8 | 1.94 | 68.09 |
| MSD | Vanilla-FM | 98.34 | 100.00 | 100.00 | 66.3 | 1.70 | 71.40 |
| MSD | Vanilla-FM+Proj | 97.96 | 100.00 | 100.00 | 64.1 | 7.32 | 64.66 |
| MSD | Weighted-PBFM | 99.88 | 100.00 | 100.00 | 62.7 | 14.31 | 57.67 |
| MSD | PCGrad-PBFM | 97.99 | 100.00 | 100.00 | 61.3 | 13.98 | 56.39 |
| MSD | Std-ConFIG-PBFM | 91.68 | 100.00 | 100.00 | 58.2 | 15.90 | 51.98 |
| MSD | **PhysArch-Flow (Ours)** | 98.73 | **100.00** | **100.00** | 61.3 | **15.44** | 55.33 |
| ResPlan | DDPM-Guided | 99.78 | 100.00 | 100.00 | 44.7 | 2.35 | 46.24 |
| ResPlan | GSDiff-Guided | 99.91 | 100.00 | 100.00 | 44.8 | 2.25 | 45.36 |
| ResPlan | Vanilla-FM | 99.07 | 100.00 | 100.00 | 44.8 | 0.93 | 47.48 |
| ResPlan | Vanilla-FM+Proj | 98.67 | 100.00 | 100.00 | 43.8 | 4.59 | 43.84 |
| ResPlan | Weighted-PBFM | 99.20 | 100.00 | 100.00 | 42.9 | 8.64 | 40.00 |
| ResPlan | PCGrad-PBFM | 99.29 | 100.00 | 100.00 | 42.0 | 9.26 | 38.71 |
| ResPlan | Std-ConFIG-PBFM | 94.60 | 100.00 | 100.00 | 42.4 | 8.56 | 39.82 |
| ResPlan | **PhysArch-Flow (Ours)** | 98.85 | **100.00** | **100.00** | 42.1 | **9.80** | 38.17 |

### Full-Year (8,760 h) EnergyPlus 24.1.0 Verification — Eight Configurations (`outputs/energyplus_v11/`, 1,152 runs)

All 1,152 leak-free annual TMY3 simulations (matched EPW `Site:Location`, 0.35 ACH infiltration, room-type internal heat gains, 36-sector urban shading blocks) converged (`24/24` per cell, zero Severe/Fatal errors). Values are annual total EUI (`kWh/(m²·yr)`):

| Dataset | ASHRAE Climate (TMY3) | GT | V-FM | GSDiff | V-FM+P | No-Urb | W-PBFM | PCGrad | PhysArch-Flow (C/H) | $r / \rho$ (Comp-5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MSD | Marine Mild 3C (San Francisco) | 147.6 | 148.0 | 164.5 | 156.9 | 149.7 | **131.6** | 139.6 | 137.7 (79/58) | 0.778 / 0.835 |
| MSD | Hot-Humid 2A (Tampa) | 199.5 | 198.8 | 215.9 | 205.5 | 198.2 | 179.8 | 182.1 | **179.0** (164/15) | 0.878 / 0.901 |
| MSD | Continental 5A (Chicago) | 225.4 | 235.4 | 249.7 | 235.4 | 226.6 | 186.6 | **186.0** | 187.4 (70/117) | 0.909 / 0.932 |
| ResPlan | Marine Mild 3C (San Francisco) | **92.3** | 104.1 | 113.0 | 110.7 | 102.3 | 96.4 | 93.6 | 96.6 (64/33) | 0.732 / 0.783 |
| ResPlan | Hot-Humid 2A (Tampa) | 147.9 | 159.1 | 168.3 | 165.0 | 157.4 | 146.9 | **143.3** | 145.6 (137/8) | 0.834 / 0.843 |
| ResPlan | Continental 5A (Chicago) | 147.6 | 166.4 | 173.3 | 164.6 | 158.2 | 141.4 | 143.8 | **134.8** (58/76) | 0.852 / 0.877 |

### Multi-Seed Stability & Paired Canyon Orientation Intervention (`outputs/stats_v11/`, `outputs/ablations_v9/`)

- **3-Seed Stability on MSD (seeds `{42, 123, 777}`, 4-layer $d=192$, sample mean ± SD):**
  - `Vanilla-FM`: CVR `99.91 ± 0.16%`, Egress `0.53 ± 0.70%`, EUI `0.98 ± 0.02`, Area MAE `2.32 ± 0.03 m²`, UAG `+0.39 ± 0.54%`
  - `Weighted-PBFM`: CVR `0.36 ± 0.41%`, Egress `99.64 ± 0.41%`, EUI `0.75 ± 0.00`, Area MAE `1.75 ± 0.09 m²`, UAG `+4.76 ± 0.59%`
  - `PCGrad-PBFM`: CVR `0.27 ± 0.27%`, Egress `99.91 ± 0.16%`, EUI `0.68 ± 0.01`, Area MAE `2.36 ± 0.11 m²`, UAG `+5.68 ± 0.92%`
  - **`PhysArch-Flow`**: CVR **`0.18 ± 0.16%`**, Egress **`100.00 ± 0.00%`**, EUI `0.69 ± 0.01`, Area MAE `2.32 ± 0.10 m²`, UAG `+5.68 ± 0.62%`
- **Paired East–West vs. North–South Canyon Intervention ($N = 512$ pairs per dataset):** Swapping synthesized layouts into the orthogonal street canyon degrades composite physics loss in **97.85%** of MSD pairs (`4.9184` vs. `5.8431`, +15.83% gain, $p < 10^{-16}$) and **83.20%** of ResPlan pairs (`4.4044` vs. `4.7160`, +6.61% gain, $p < 10^{-16}$).

### Reproducing `v11` Annual EnergyPlus & Statistical Rigor Suites

```bash
modal run scripts/modal_energyplus_v11.py --mode all --num-eval 24
modal run scripts/modal_stats_v11.py --task all
python scripts/make_builsim_figures.py
```

## Datasets

Public benchmark floorplans are loaded via HuggingFace `datasets`:
- **Modified Swiss Dwellings (MSD):** `philippds/modified-swiss-dwellings-enriched`
- **ResPlan:** `Tristan12138/resplan-fp`

## Authors

- **Mohammad Amin Moradi** — School of Architecture and Engineering, University College of Rouzbahan, Mazandaran, Iran
- **Zahra Moradi** *(Corresponding Author, `zahra_moradi@modares.ac.ir`)* — Department of Geography and Urban Planning, Faculty of Humanities, Tarbiat Modares University, Tehran, Iran
- **Navid Niazkar** — Department of Mathematics and Industrial Engineering, Polytechnique Montréal, Montreal, Quebec, Canada

## Citation

```bibtex
@article{moradi2026physarchflow,
  title   = {PhysArch-Flow: Cross-Scale Urban Microclimate and Code-Constrained Vector Flow Matching for Energy-Aware Architectural Synthesis},
  author  = {Moradi, Mohammad Amin and Moradi, Zahra and Niazkar, Navid},
  journal = {Building Simulation},
  year    = {2026},
  note    = {Submitted for peer review}
}
```

## License

Released under the [MIT License](LICENSE).
