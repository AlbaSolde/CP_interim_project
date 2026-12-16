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
python main.py --task2
python main.py --task3
python main.py --task4
```

Figures are displayed interactively using Matplotlib.

To display the available command-line arguments:

```bash
python main.py --help
```

## Tasks and Experiments

### Task 1 — Numerical Integration (RK4)

The numerical solver is implemented in `rk4_solver.py` and is shared by all other tasks. It supports both instantaneous and delayed feedback. There is no separate command-line option for Task 1.

### Task 2 — Baseline Stabilization (Negative Feedback)

```bash
python main.py --task2
```

Investigates the evolution of the physical system and controller weights in the absence of sensor delay.

| Parameter | Value |
| --- | ---: |
| Sensor delay $\tau$ | 0 |
| Learning rate $\eta$ | 0.1 |
| Time step $h$ | 0.01 |
| Integration steps $n$ | 10,000 |
| Simulation time | 100 s |

Outputs: state-variable evolution and final state printed to the terminal.

### Task 3 — Bifurcation & Delay Analysis (Positive Feedback)

```bash
python main.py --task3
```

Investigates the effect of the sensor delay and learning rate on system stability..

| Experiment | Sensor delay $\tau$ | Learning rate $\eta$ |
| --- | --- | --- |
| Varying delay | 0.01, 0.05, 0.1, 0.2 | 0.1 |
| Delay contour plots | 0.01–0.20 (50 linearly spaced samples) | 0.1 |
| Varying learning rate | 0.05 | 0.01, 1, 10, 100 |
| Learning-rate contour plots | 0.05 | 0.01–100 (100 logarithmically spaced samples) |
| Stability diagram | 0.01–0.30 (100 linearly spaced samples) | 0.01–10,000 (121 logarithmically spaced samples) |

Outputs: time series, contour plots, stability diagram, estimated critical parameter values printed to the terminal, and numerical stability results saved in `stability_results.npz`.

### Task 4 — Phase Space & Lyapunov Diagnostics

```bash
python main.py --task4
```

Shows different dynamical regimes through phase-space trajectories and sensitivity to initial conditions.

The learning rate is fixed at $\eta=0.1$ and the integration time step at $h=0.01$.

| Experiment | Sensor delay $\tau$ | Steps |
| --- | --- | ---: |
| Phase portraits | 0.1, 0.207, 0.2075 | 3,000 |
| Finite-time Lyapunov estimates | 0.01, 0.1, 0.2, 0.20495313, 0.20496094, 0.207, 0.2075, 0.208, 0.21 | 3,000 |

Outputs: physical phase portraits, controller weight trajectories and finite-time Lyapunov curves.

## Reproducibility

All tasks use the same initial conditions:

- $x_0=0.1$, $v_0=0$.
- Initial weights independently sampled from the uniform interval $[-0.099,0.099]$.
- Random seed: `7`.

Physical constants are defined in `f.py`. Experiment-specific parameters, including sensor delays, learning rates and integration steps, are defined in the `run()` function of each task file. Modify these values to explore additional configurations.
