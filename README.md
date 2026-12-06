# PhysArch-Flow

[![CI](https://github.com/moaminmo/PhysArch-Flow/actions/workflows/ci.yml/badge.svg)](https://github.com/moaminmo/PhysArch-Flow/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/pytorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Official reference implementation and benchmark artifacts for **PhysArch-Flow** (*Cross-Scale Urban Microclimate and Code-Constrained Vector Flow Matching for Energy-Aware Architectural Synthesis*).

PhysArch-Flow generates multi-room residential floorplans directly as continuous 2-cell polygonal complexes conditioned on an architectural brief and a 36-sector urban street-canyon field. During unrolled Rectified Flow training, the model evaluates building thermodynamics, EN 17037 daylighting, geometric buildability, and spectral fire-egress connectivity on terminal ODE predictions, merging task gradients via Hierarchical Norm-Preserving Tangent-ConFIG and finishing inference with a 25-step physics-coupled proximal projection prior to EnergyPlus 24.1.0 IDF serialization.

![Qualitative comparison on ResPlan](outputs/modal_resplan_v9/floorplan_comparison.png)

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

### 2. Full-Scale Cloud GPU Training (Modal A10G)

Full 80-epoch benchmarks across Modified Swiss Dwellings ($N = 3{,}500$) and ResPlan ($N = 5{,}000$) use [Modal](https://modal.com/):

```bash
modal run scripts/modal_train.py --dataset msd --max-samples 3500 --epochs 80 --batch-size 64 --local-out outputs/modal_msd_v9
modal run scripts/modal_train.py --dataset resplan --max-samples 5000 --epochs 80 --batch-size 64 --local-out outputs/modal_resplan_v9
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

## Archived Benchmark Results (`v9`)

All summary JSONs, sample EnergyPlus `.idf` exports, and comparison plots from the paper runs are archived in [`outputs/`](outputs/).

### Cross-Dataset Benchmark ($N = 400$ held-out complexes each)

| Dataset | Method | CVR (%) ↓ | RC EUI [kWh/(m²·day)] ↓ | DH (°C·h) ↓ | Daylight Def. ↓ | $\lambda_2$ ↑ | Egress (%) ↑ | Area MAE (m²) ↓ | UAG (%) ↑ ($p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MSD | DDPM-Guided | 96.00 | 0.9591 | 371.98 | 0.0078 | 0.0227 | 9.75 | 1.144 | +2.53 (0.092) |
| MSD | Vanilla-FM | 99.25 | 0.9757 | 379.83 | 0.0048 | 0.0115 | 3.00 | 2.039 | +2.25 (0.111) |
| MSD | PostHoc-Guided | 62.25 | 0.9691 | 364.10 | 0.0098 | 0.1138 | 50.75 | 3.320 | +5.42 (0.002) |
| MSD | Weighted-PBFM | 0.00 | 0.6320 | 268.36 | 0.1283 | 0.5638 | 100.00 | 1.979 | +6.83 ($4\times 10^{-4}$) |
| MSD | No-Urban-Ablation | 1.00 | 0.7893 | 317.34 | 0.0697 | 0.3116 | 99.00 | 2.967 | +2.15 (0.070) |
| MSD | **PhysArch-Flow (Ours)** | **0.00** | **0.6250** | **262.56** | 0.1597 | 0.5543 | **100.00** | 3.135 | **+7.70** ($1\times 10^{-4}$) |
| ResPlan | DDPM-Guided | 79.50 | 0.6935 | 313.34 | 0.0376 | 0.1882 | 39.50 | 2.582 | +0.71 (0.392) |
| ResPlan | Vanilla-FM | 98.25 | 0.7202 | 329.07 | 0.0285 | 0.0519 | 13.25 | 2.877 | +0.54 (0.447) |
| ResPlan | PostHoc-Guided | 63.75 | 0.7352 | 321.32 | 0.0271 | 0.2872 | 64.00 | 6.527 | +2.31 (0.135) |
| ResPlan | Weighted-PBFM | 0.00 | 0.5300 | 240.18 | 0.1132 | 1.0426 | 100.00 | 4.258 | +2.48 (0.115) |
| ResPlan | No-Urban-Ablation | 0.00 | 0.5708 | 262.16 | 0.0978 | 0.8065 | 100.00 | 4.364 | +0.87 (0.292) |
| ResPlan | **PhysArch-Flow (Ours)** | **0.00** | **0.4809** | **220.27** | 0.1650 | **1.1301** | **100.00** | 4.615 | **+3.18** (0.055) |

![Pareto front and Fiedler connectivity on MSD](outputs/modal_msd_v9/pareto_comparison.png)

### Independent EnergyPlus 24.1.0 Multi-Climate Verification (288 runs)

| Dataset | ASHRAE Climate (TMY3) | Vanilla-FM EP EUI | PhysArch-Flow EP EUI | EUI Cut (%) ↑ | Pearson $r$ ($R^2$) | $p$-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| MSD | Marine Mild 3C (San Francisco, CA) | 0.5019 | 0.4370 | +12.95% | 0.7888 (0.6223) | $2.76 \times 10^{-11}$ |
| MSD | Hot-Humid 2A (Tampa, FL) | 0.5423 | 0.4402 | +18.82% | 0.8086 (0.6538) | $3.64 \times 10^{-12}$ |
| MSD | Continental 5A (Chicago, IL) | 0.5159 | 0.4380 | +15.09% | 0.8970 (0.8046) | $6.39 \times 10^{-18}$ |
| ResPlan | Marine Mild 3C (San Francisco, CA) | 0.3318 | 0.2800 | +15.61% | 0.8700 (0.7568) | $1.00 \times 10^{-15}$ |
| ResPlan | Hot-Humid 2A (Tampa, FL) | 0.3514 | 0.2781 | +20.85% | 0.8979 (0.8062) | $5.26 \times 10^{-18}$ |
| ResPlan | Continental 5A (Chicago, IL) | 0.3482 | 0.2768 | +20.49% | 0.9320 (0.8687) | $6.60 \times 10^{-22}$ |

### Multi-Seed Stability & Paired Canyon Orientation Intervention (`outputs/ablations_v9/`)

- **3-Seed Stability (MSD, seeds `{42, 123, 777}`, 4-layer $d=192$):** CVR `0.18 ± 0.13%`, Egress `100.00 ± 0.00%`, EUI `0.69 ± 0.01 kWh/(m²·day)` (vs. `0.98 ± 0.02` Vanilla-FM), UAG `+5.68 ± 0.51%`.
- **Paired East–West vs. North–South Canyon Intervention ($N = 512$ pairs per dataset):** Swapping synthesized layouts into the orthogonal street canyon degrades composite physics loss in **97.85%** of MSD pairs (`4.9184` vs. `5.8431`, +15.83% gain, $p < 10^{-16}$) and **83.20%** of ResPlan pairs (`4.4044` vs. `4.7160`, +6.61% gain, $p < 10^{-16}$).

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
  journal = {Building and Environment},
  year    = {2026},
  note    = {Submitted for publication}
}
```

## License

Released under the [MIT License](LICENSE).
