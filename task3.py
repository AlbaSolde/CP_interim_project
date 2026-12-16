from rk4_solver import rk4_solver
from plots import plot_results, plot_per_var, plot_stability
import numpy as np

STABILITY_TOL = 1e-3

def run(S0):
    h = 0.01
    n = 3000

    # Experiment 1: varying sensor delay
    print('Experiment 1: varying tau with fixed eta at 0.1')
    eta = 0.1
    taus = [0.01, 0.05, 0.1, 0.2]
    for tau in taus:
        t, S = rk4_solver(S0.copy(), n, h, tau, eta)
        plot_results(t, S, tau, eta, True, False)
    taus = np.linspace(0.01, 0.2, 50)
    sweep(S0, h, n, taus, eta, True)

    # Experiment 2: varying learning rate
    print('Experiment 2: varying eta with fixed tau at 0.05')
    tau = 0.05
    etas = [0.01, 1, 10, 100]
    for eta in etas:
        t, S = rk4_solver(S0.copy(), n, h, tau, eta)
        plot_results(t, S, tau, eta, False, True)
    etas = np.geomspace(0.01, 100, 100)
    sweep(S0, h, n, etas, tau, False)

    # Experiment 3: varying both parameters
    print('Experiment 3: stability diagram')
    taus = np.linspace(0.01, 0.3, 100)
    etas = np.geomspace(0.01, 10000, 121)
    stability = np.full((len(etas), len(taus)), np.nan)
    for i, eta in enumerate(etas):
        for j, tau in enumerate(taus):
            with np.errstate(over='ignore', invalid='ignore'):
                t, S = rk4_solver(S0.copy(), n, h, tau, eta)
            # Check numerical overflow
            if not np.all(np.isfinite(S)):
                stability[i, j] = np.inf
            else:
                # Maximum residual angular displacement
                stability[i, j] = np.max(
                    np.abs(S[int(0.8*n):, 0])
                )
        print(f'Learning rate {i+1}/{len(etas)} '
            f'completed: eta = {eta:.4f}')

    critical_tau, critical_eta = critical_boundary(taus, etas, stability, tol=STABILITY_TOL)
    np.savez('stability_results.npz',taus=taus,etas=etas,stability=stability,critical_tau=critical_tau,critical_eta=critical_eta,S0=S0,h=h,n=n,tol=STABILITY_TOL)
    print('\n--- CRITICAL LEARNING RATES ---')
    for tau, eta_c in zip(taus, critical_eta):
        print(f'tau = {tau:.3f} -> eta_c = {eta_c:.4f}')
    print('\n--- CRITICAL SENSOR DELAYS ---')
    for eta, tau_c in zip(etas, critical_tau):
        print(f'eta = {eta:.4f} -> tau_c = {tau_c:.4f}')
    plot_stability(taus, etas, stability, tol=STABILITY_TOL)

def sweep(S0, h, n, values, fixed, varying_tau):
    records = []
    for value in values:
        tau, eta = (value, fixed) if varying_tau else (fixed, value)
        t, S = rk4_solver(S0.copy(), n, h, tau, eta)
        records.append((value, S))
    plot_per_var(records, t, varying_tau)


# critical boundary
def critical_boundary(taus, etas, stability, tol=1e-3):

    critical_tau = np.full(len(etas), np.nan)
    critical_eta = np.full(len(taus), np.nan)

    stable = np.isfinite(stability) & (stability < tol)

    # Critical tau for each eta
    for i in range(len(etas)):

        for j in range(1, len(taus)):

            if stable[i, j-1] and not stable[i, j]:

                critical_tau[i] = (
                    taus[j-1] + taus[j]
                ) / 2

                break

    # Critical eta for each tau
    for j in range(len(taus)):

        for i in range(1, len(etas)):

            if stable[i-1, j] and not stable[i, j]:

                critical_eta[j] = np.sqrt(
                    etas[i-1] * etas[i]
                )

                break

    return critical_tau, critical_eta
