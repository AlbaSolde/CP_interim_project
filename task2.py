from rk4_solver import rk4_solver
from plots import plot_results, phase_portrait


def run(S0):
    # Baseline stabilization (no sensor delay)
    h = 0.01
    n = 10000
    tau = 0.0
    eta = 0.1
    t, S = rk4_solver(S0.copy(), n, h, tau, eta)
    print('Final state:', S[-1])
    plot_results(t, S, tau, eta, False, False)
    phase_portrait(S, tau, eta, False, False)
