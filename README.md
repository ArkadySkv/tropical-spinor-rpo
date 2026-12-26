# `tropical-spinor-rpo`: Sub-Microsecond Riemannian–Tropical Rendezvous and Docking with Tumbling Orbital Debris

[![DOI](https://shields.io)]([https://zenodo.org](https://zenodo.org/records/25637150))
[![CUDA](https://shields.io)](csrc/riemannian_belavkin_rpo.cu)
[![Dataset](https://shields.io)](scripts/eval_speedplus_real_shadow_tensor.py)
[![License: MIT](https://shields.io)](LICENSE)

**Author:** Arkadii O. Skvortsov (*Independent Autonomous Systems & Geometric AI Researcher, Russia*)

A singularity-free, $O(1)$ geometric-algebraic Guidance, Navigation, and Control (GNC) architecture on the tangent bundle $T(\mathbb{S}^3_+ \ltimes \mathbb{R}^3)$ for autonomous rendezvous and docking with uncooperative, tumbling space debris under extreme specular solar glare and eclipse shadows.

---

## Key Breakthroughs & Experimental Highlights

1. **Full 1,017.8 m Two-Echelon 6-DOF Autonomous Capture (`Approach 8`):**
   - **Terminal Position Error:** **`0.22 cm`** (9$\times$ tighter than the RemoveDEBRIS `< 2.0 cm` capture limit).
   - **Terminal Geodesic Attitude Error:** **`0.895 deg`** (well inside the `< 1.50 deg` capture limit for a target tumbling at `3.5 deg/s`).
   - **Continuous Camera Target Lock:** **`95.39% – 97.00%`** inside a $\pm 15^\circ$ optical FoV across the entire kilometer-scale approach via a **curved Ehresmann connection** on $\mathbb{S}^3_+ \ltimes \mathbb{R}^3$.
   - **Total Mission $\Delta v$:** **`16.80 m/s`** (`9.27 m/s` Echelon 1 CW transfer + `1.98–7.53 m/s` Echelon 2 Bellman-damped docking).
2. **Real Hardware Domain-Gap Reduction on ESA SPEED+ v2 (`900 Full-HD Frames`):**
   - **`Lightbox` (Earth Albedo):** Cuts attitude error by **`49.0%`** (`1.460 deg -> 0.744 deg`) and position error by **`60.0%`** (`3.75 cm -> 1.50 cm`) over Standard MEKF.
   - **`Sunlamp` (Direct Solar Arc Lamp on MLI Foil):** Cuts position error by **`54.4%`** (`10.48 cm -> 4.78 cm`) and attitude error by **`28.6%`** (`4.243 deg -> 3.030 deg`) using **zero-lag $O(1)$ tropical Lie-shift filtering** and **tropical-gated $\mathfrak{su}(2)$ Casimir energy stabilization**.
3. **Bit-Exact Fused C++/CUDA Flight Kernel (`csrc/riemannian_belavkin_rpo.cu`):**
   - **Layer 0 ($\mathbb{F}_2$ Zhegalkin Glare Gate):** **`169.32 µs`** per full-HD (`1920x1200`) frame (`> 5,900 FPS`).
   - **Layers 1–3 (Fused Tropical-Casimir Observer + CW + LTV-LQR):** **`5.48 µs`** for $B = 256$ parallel spacecraft (**`0.0214 µs/spacecraft`**) — an **`84.07x – 142.9x` speedup** over eager PyTorch with **`0.00e+00`** numerical discrepancy.

---

## Four-Layer Mathematical Architecture

| Layer | Mathematical Structure | Complexity | Flight Role |
| :--- | :--- | :---: | :--- |
| **Layer 0** | Zhegalkin Polynomial Ring over $\mathbb{F}_2 = (\{0,1\}, \oplus, \wedge)$ | $O(HW)$ bitwise | Certifies structural edge purity $\eta_{\text{glare}} \in [0,1]$ & MLI saturation $s_{\text{glare}}$ without CNNs |
| **Layer 1** | Tropical Semiring $(\mathbb{R}_{\max}, \oplus, \otimes)$ + $\mathfrak{su}(2)$ Casimir Sphere | $O(1)$ (no $6\times 6$ inv) | Zero-lag Lie-shift observer + Hilbert-ball outlier cap ($\theta_{\max}=0.045\text{ rad}$) |
| **Layer 2** | Analytical CW State-Transition $\Phi_{rv}(T)^{-1}$ + Curved Ehresmann Lift | $O(1)$ closed-form | Two-burn transfer ($1\text{ km} \to 50\text{ m}$), inflection braking (`1.02 cm/s`), continuous LoS lock |
| **Layer 3** | Quintic $C^2$ S-Curve + Bellman-Damped SLERP LTV-LQR | $O(1)$ closed-form | Releases slew momentum ($\dot{\alpha}_w(1)=0$) for sub-centimeter docking |

---

## Benchmark Summary

### 1. Real ESA SPEED+ v2 Benchmark (900 Frames @ `1920x1200`)

| Domain | Mean $\mathbb{F}_2$ Purity | Max Glare Sat | Standard MEKF (`Rot / Pos`) | **Ours $O(1)$ Tropical (`Rot / Pos`)** | Error Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Synthetic`** | `99.26%` | `9.89%` | `0.715 deg / 1.86 cm` | **`0.552 deg / 1.17 cm`** | `-22.8% / -37.1%` |
| **`Lightbox`** | `98.79%` | `23.85%` | `1.460 deg / 3.75 cm` | **`0.744 deg / 1.50 cm`** | **`-49.0% / -60.0%`** |
| **`Sunlamp`** | `81.97%` | `26.32%` | `4.243 deg / 10.48 cm` | **`3.030 deg / 4.78 cm`** | **`-28.6% / -54.4%`** |

### 2. Evolutionary Ablation Across 8 Control Architectures (`B=256` Spacecraft)

| Milestone | Range (m) | Pos Err (cm) | Rot Err (deg) | Total $\Delta v$ (m/s) | FoV Lock | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Approach 1 (Baseline) | `12 -> 1.5` | `4.60` | `3.107` | `2.64` | `42.36%` | Baseline |
| Approach 2 (Global Cayley) | `12 -> 1.5` | `0.64` | `33.820` | `1.27` | `71.40%` | Equator singularity ($q_0=0$) |
| Approach 3 ($\mathbb{S}^3_+$ + QNG) | `12 -> 1.5` | `6.71` | **`0.620`** | `3.27` | `94.95%` | Close-range breakthrough |
| Approaches 4–6 (Far-Range) | `1017.8 -> 1.5` | `> 3892` | `> 18.97` | `> 18.15` | `64–75%` | Coriolis / gate overshoot |
| Approach 7 (Entry Quintic) | `1017.8 -> 1.5` | `67.80` | `1.359` | `31.06` | `66.90%` | Attitude solved (`< 1.50 deg`) |
| **Approach 8 (Ours)** | **`1017.8 -> 1.5`** | **`0.22`** | **`0.895`** | **`16.80`** | **`95.39%`** | **CHAMPION (All limits beat)** |

---

## Repository Structure & Quickstart

```text
tropical-spinor-rpo/
├── csrc/
│   └── riemannian_belavkin_rpo.cu        # Custom C++/CUDA flight kernels (Layer 0 F2 + Layers 1-3)
├── models/
│   └── spinor_glare_rpo.py               # Boolean F2 Zhegalkin detector & SU(2) spinor primitives
├── scripts/
│   ├── run_orbital_rpo_v8_inflection_ltv_lqr.py   # Champion 1,017.8m two-echelon 6-DOF mission
│   ├── eval_speedplus_real_shadow_tensor.py       # Real ESA SPEED+ v2 900-frame benchmark
│   ├── benchmark_cuda_kernel.py                   # C++/CUDA vs PyTorch Eager latency benchmark
│   ├── run_master_ablation_benchmark.py           # Full 8-approach ablation & JSON exporter
│   └── generate_publication_figures.py            # Generates 300 DPI IEEE figures
├── notebooks/
│   └── 01_orbital_rpo_and_speedplus_walkthrough.ipynb  # Interactive 3D & SPEED+ visualization
├── results/
│   └── master_benchmark.json             # Reproducible numerical metrics
└── paper/
    ├── main.pdf                          # Compiled IEEE-format manuscript
    └── figures/                          # 300 DPI publication plots
```

### Run Benchmarks
```bash
# 1. Run Champion 1,017.8m Two-Echelon Orbital RPO Simulation
PYTHONPATH=. python3 scripts/run_orbital_rpo_v8_inflection_ltv_lqr.py

# 2. Evaluate on Real ESA SPEED+ v2 Domains (requires data/speedplusv2)
PYTHONPATH=. python3 scripts/eval_speedplus_real_shadow_tensor.py

# 3. Compile & Benchmark Custom C++/CUDA Flight Kernel
PYTHONPATH=. python3 scripts/benchmark_cuda_kernel.py
```
