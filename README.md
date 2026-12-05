# Stability, Bifurcations, and Feedback Loops in Coupled AI-Physical Dynamical Systems

**Computational Physics — Interim Project**  
HPC Master's Programme | Sofia University | 2026–2027

Author: Alba Soldevilla

## Overview

This project investigates the stability of a coupled AI-physical dynamical system consisting of a linearized inverted pendulum and an online adaptive linear controller.


## Requirements

- Python 3
- NumPy
- Matplotlib

No external numerical integration library is required.

## Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/AlbaSolde/CP_interim_project.git
cd CP_interim_project
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

## Project Structure

```text
CP_interim_project/
├── main.py          # Command-line entry point and initial conditions
├── f.py             # Derivatives
├── rk4_solver.py    # RK4 solver and delayed-state interpolation
├── plots.py         # Visualization functions
├── task2.py         # Baseline stabilization
├── task3.py         # Bifurcation and delay analysis
├── task4.py         # Phase space and Lyapunov diagnostics
└── README.md
```

## Usage

Each task can be executed independently. All experiments associated with the selected task are run automatically, using the parameters defined in its corresponding Python file.

```bash
python main.py -task2
python main.py -task3
python main.py -task4
```

Use the `--save` flag to save figures instead of displaying them interactively:

```bash
python main.py -task3 --save
```

Figures are saved as numbered PNG files in `figures/task3/`. Interactive plotting requires an available Matplotlib graphical backend.

To display the available command-line arguments:

```bash
python main.py --help
```

## Tasks and Experiments

### Task 1 — Numerical Integration (RK4)

The numerical solver is implemented in `rk4_solver.py` and is shared by all other tasks. It supports both instantaneous and delayed feedback. There is no separate command-line option for Task 1.

### Task 2 — Baseline Stabilization (Negative Feedback)

```bash
python main.py -task2
```

Investigates the evolution of the physical system and controller weights in the absence of sensor delay.

| Parameter | Value |
| --- | ---: |
| Sensor delay $\tau$ | 0 |
| Learning rate $\eta$ | 0.1 |
| Time step $h$ | 0.01 |
| Integration steps $n$ | 10,000 |
| Simulation time | 100 s |

Outputs: state-variable evolution, physical phase portrait, weight trajectory and final state.

### Task 3 — Bifurcation & Delay Analysis (Positive Feedback)

```bash
python main.py -task3
```

Investigates the effect of the sensor delay and learning rate on system stability. The default time step is $h=0.01$, with 3,000 integration steps (30 s).

| Experiment | Sensor delay $\tau$ | Learning rate $\eta$ |
| --- | --- | --- |
| Varying delay | 0.01, 0.1, 0.207, 0.2075, 0.21 | 0.1 |
| Delay contour plots | 0.01–0.20 (50 samples) | 0.1 |
| Varying learning rate | 0.23 | 0.01, 0.05, 0.1, 0.5 |
| Learning-rate contour plots | 0.23 | 0.01–0.50 (100 samples) |
| Stability diagram | 0.01–0.40 (40 samples) | 0.01–0.50 (20 samples) |
| Hopf analysis | 0.20 (reference delay) | 0.1 |
| Hopf self-consistency | 0.01–0.20 (30 samples) | 0.1 |

The stability diagram uses the maximum absolute displacement over the final 20% of the simulation. An approximate stability boundary is identified using a residual-amplitude threshold of $10^{-3}$. 

Outputs: time series, phase portraits, contour plots, stability diagram and Hopf diagnostics.

### Task 4 — Phase Space & Lyapunov Diagnostics

```bash
python main.py -task4
```

Investigates different dynamical regimes through phase-space trajectories, sensitivity to initial conditions and residual oscillation amplitudes.

The learning rate is fixed at $\eta=0.1$ and the integration time step at $h=0.01$.

| Experiment | Sensor delay $\tau$ | Steps |
| --- | --- | ---: |
| Phase portraits | 0.01, 0.20715, 0.21 | 3,000 |
| Finite-time Lyapunov estimates | 0.01, 0.1, 0.207, 0.2075, 0.208, 0.21 | 3,000 |
| Limit-cycle amplitude test | 0.2071–0.2072 (11 samples) | 10,000 |

The Lyapunov diagnostic compares two trajectories whose initial angular displacements differ by $10^{-4}$. The limit-cycle test compares maximum absolute displacements over two successive late-time windows (60–80% and 80–100% of the simulation).

Outputs: physical phase portraits, controller weight trajectories, finite-time Lyapunov curves and amplitude diagnostics printed to the terminal.

## Reproducibility

All tasks use the same initial conditions:

- $x_0=0.1$, $v_0=0$.
- Initial weights independently sampled from the uniform interval $[-0.099,0.099]$.
- Random seed: `7`.

Physical constants are defined in `f.py`. Experiment-specific parameters, including sensor delays, learning rates and integration steps, are defined in the `run()` function of each task file. Modify these values to explore additional configurations.
