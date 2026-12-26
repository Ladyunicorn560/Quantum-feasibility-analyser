# Quantum Attack Feasibility Analyser

[![Live App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://quantum-feasibility-analyser.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)

An interactive Streamlit tool for evaluating whether RSA cryptosystems can be factored under a given quantum-hardware budget. It combines surface-code resource modeling (GE21, G25), Ekerå–Håstad parameter search across key sizes, trade-off frontiers, sensitivity analysis, and saved validation experiments from Azure Quantum and Qiskit.

**Live app:** https://quantum-feasibility-analyser.streamlit.app/

---

## Features (5 Tabs)

| Tab | What it shows |
|---|---|
| **1. Feasibility** | Given key size, qubit budget, error rate, cycle/reaction times, time limit, and target success probability, returns a **FEASIBLE / INFEASIBLE** verdict with qubits, code distance, factories, runtime, and success probability. If infeasible, shows what single lever (more qubits, lower `p`, or more time) would flip the verdict, plus a Webster 2026 reference comparison and JSON export. |
| **2. Architecture comparison** | Side-by-side comparison of **Gidney–Ekerå 2021 (GE21)**, **Gidney 2025 (G25)**, and **Webster et al. 2026 (Pinnacle, qLDPC)** — published specs vs. model outputs at your hardware settings — plus a model validation table against published numbers. |
| **3. Trade-offs & sensitivity** | Interactive frontiers (**A.** qubits vs. error rate, **B.** qubits vs. runtime, **C.** max tolerable `p` vs. qubit budget), local elasticity bars, one-at-a-time (OAT) sensitivity table at the volume-optimal design, and optional global **Morris screening** (`SALib`). |
| **4. Key-size scaling** | Ekerå–Håstad single-run resource search across modulus sizes from **1024 to 16,384 bits** using your cycle and reaction times. |
| **5. Supporting experiments** | Saved outputs from earlier notebook experiments: **Azure Quantum Resource Estimator** (GE21 & G25 RSA-2048), **Qiskit** Shor gate-count scaling (`n = 4..20`), **Shor's algorithm for `N = 15`**, and the published GE21 → G25 qubit/runtime attribution. |

---

## Quick Start

### 1. Clone and install dependencies
```bash
git clone https://github.com/Ladyunicorn560/Quantum-feasibility-analyser.git
cd Quantum-feasibility-analyser
pip install -r requirements.txt
```

### 2. Run the web app
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

### 3. Run the RSA-2048 model standalone (CLI)
```bash
python qre_model.py
```
Generates validation, frontier plots (`PNG`), OAT/Morris sensitivity, and an ECC-256 rough check in `./out/` (`results.json`, `report.txt`, and frontier figures).

---

## Project Structure

```text
.
├── app.py              # Streamlit front-end (all 5 tabs, presets, Plotly charts, JSON export)
├── qre_model.py        # RSA-2048 surface-code engine (GE21, G25), frontiers, OAT & Morris sensitivity, ECC-256 check
├── eh_model.py         # Ekerå–Håstad / Shor cost estimator and feasibility wrappers across modulus sizes
├── requirements.txt    # Python dependencies (streamlit, numpy, scipy, pandas, plotly, matplotlib, SALib)
└── .gitignore          # Excludes __pycache__, virtualenvs, generated out/ artifacts, etc.
```

---

## Default Inputs & Sanity Check

The default sidebar configuration (`RSA-2048`, `1M` qubits, `p = 1e-3`, `1 µs` cycle, `10 µs` reaction, `7 days`, `90%` required success) reproduces the baseline reference point:

- **Verdict:** Feasible (**G25**, code distance `27`, `2` factories)
- **Physical qubits:** `966,046`
- **Runtime per shot:** `13.27 h`
- **Single-shot success:** `97.77%`
- **P(success within 7 d):** `99.79%`
- **Expected runtime:** `5.20 d`

Sidebar presets also let you jump straight to an **infeasible case** (`500k` qubits) and a **GE21-era** budget (`20M` qubits, `10 h`, `65%`).

---

## Dependencies

- `streamlit >= 1.50`
- `numpy`, `scipy`, `pandas`
- `plotly`, `matplotlib`
- `SALib` *(used for global Morris sensitivity screening in Tab 3)*

---

## Notes & Limitations

- **RSA-2048 engine (`qre_model.py`):** Surface-code model (`threshold = 1e-2`, prefactor `A = 0.1`), CCZ factories, and optional yoked cold storage. **GE21** uses published inputs only. For **G25**, hot-tile count and depth were calibrated to its headline qubits and runtime (so its success probability is the independent check).
- **Other key sizes (`eh_model.py`):** Ekerå–Håstad single-run cost search adapted from the Gidney–Ekerå estimator. Cycle and reaction times are rounded to whole microseconds (`datetime.timedelta`), and the maximum-tolerable-`p` search stops at `3e-3`. DLP estimators and `tabulate()` / `plot()` helpers are also present in `eh_model.py` for standalone use.
- **Webster et al. 2026 (Pinnacle, qLDPC):** Displayed as a published reference point only; it is not run through the surface-code model.
- **Tab 5 (Supporting experiments):** Displays saved summary outputs copied from earlier Azure Quantum and Qiskit notebook runs (`step5_azure.json`, `step5_qiskit.json`). No live Azure Quantum or Qiskit execution is performed by the app.
- **ECC-256 check:** Available in `qre_model.py` (`ecc_check()`) as a rough standalone check, not exposed in the Streamlit UI.
- Physical error rates must remain below the `1e-2` surface-code threshold.
- All outputs are **model estimates for research comparison**, not claims about any physical quantum device.
