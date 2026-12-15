from rk4_solver import *
from plots import *
from f import *
import numpy as np

STABILITY_TOL = 1e-3

def run(S0, run_exp1=False, run_exp2=True, run_exp3=False, run_hopf=False):
    h = 0.01
    n = 3000

    if run_exp1:
        # Experiment 1: varying sensor delay
        print('Experiment 1: varying tau with fixed eta at 0.1')
        eta = 0.1
        taus = [0.01, 0.1, 0.207, 0.2075, 0.208]
        for tau in taus:
            t, S = rk4_solver(S0.copy(), n, h, tau, eta)
            plot_results(t, S, tau, eta, True, False)
            phase_portrait(S, tau, eta, True, False)
        taus = np.linspace(0.01, 0.2, 50)
        sweep(S0, h, n, taus, eta, True)

    if run_exp2:
        # Experiment 2: varying learning rate
        print('Experiment 2: varying eta with fixed tau at 0.05')
        tau = 0.05
        etas = [0.1, 1, 10, 100, 1000, 10000]
        for eta in etas:
            t, S = rk4_solver(S0.copy(), n, h, tau, eta)
            plot_results(t, S, tau, eta, False, True)
            phase_portrait(S, tau, eta, False, True)
        etas = np.geomspace(0.1, 100, 100)
        sweep(S0, h, n, etas, tau, False)

    if run_exp3:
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
        plot_stability(taus, etas, stability, critical_tau, critical_eta, tol=STABILITY_TOL)

    if run_hopf:
        etas = [0.1, 1, 10, 100, 1000]
        taus = np.linspace(0.01, 0.23, 100)
        hopf_multiple_eta(S0, h, n, etas, taus)

        for eta, tau in [(0.1, 0.2), (100, 0.15), (1000, 0.05)]:
            hopf_experiment(S0, h, n, eta, tau)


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

# HOPF BIFURCATION
def learned_weights(S0, h, n, eta, tau, tol=1e-3):

    with np.errstate(over='ignore', invalid='ignore'):
        t, S = rk4_solver(S0.copy(), n, h, tau, eta)

    if not np.all(np.isfinite(S)):
        return None

    tail = S[int(0.8*n):, :]
    if np.max(np.abs(tail[:, :2])) >= tol:
        return None
    if np.max(np.ptp(tail[:, 2:], axis=0)) >= tol:
        return None

    return S[-1, 2], S[-1, 3]


# HOPF DELAY FOR A GIVEN PAIR OF WEIGHTS
# returns tau_H, Omega and d Re(lambda)/d tau at tau_H (nan if no crossing exists)
def hopf_delay(w1, w2):

    # First loss of local physical stability from zero delay
    if not np.all(np.isfinite([w1, w2])) or w1 <= w0_SQ or GAMMA + w2 <= 0:
        return np.nan, np.nan, np.nan

    # Characteristic polynomial in Omega^2
    coefficients = [1, 2*w0_SQ + GAMMA**2 - w2**2, w0_SQ**2 - w1**2]

    best = (np.nan, np.nan, np.nan)

    for z in np.roots(coefficients):
        if np.isclose(z.imag, 0) and z.real > 0:

            Omega = np.sqrt(z.real)

            # Critical sensor delay
            ratio = (Omega**2 + w0_SQ - 1j*GAMMA*Omega) / (w1 + 1j*w2*Omega)
            tau_H = (-np.angle(ratio) % (2*np.pi)) / Omega

            # Transversality condition
            lam = 1j * Omega
            Q = w1 + w2 * lam
            E = np.exp(-lam * tau_H)
            dlam_dtau = lam * Q * E / (2*lam + GAMMA + (w2 - tau_H*Q)*E)

            # keep the smallest delay (first crossing)
            if np.isfinite(dlam_dtau.real) and dlam_dtau.real > 0 and (np.isnan(best[0]) or tau_H < best[0]):
                best = (tau_H, Omega, dlam_dtau.real)

    return best


# HOPF BIFURCATION: single tau
def hopf_experiment(S0, h, n, eta, tau):

    print(f"\n--- LOCAL HOPF: eta={eta}, training tau={tau} ---")

    weights = learned_weights(S0, h, n, eta, tau)
    if weights is None:
        print("Equilibrium not reached.")
        return

    w1_star, w2_star = weights
    tau_H, Omega, transversality = hopf_delay(w1_star, w2_star)

    if not np.isfinite(tau_H) or tau_H <= 0:
        print("No valid destabilizing Hopf threshold found.")
        return

    print("w1*, w2*:", w1_star, w2_star)
    print("Hopf delay:", tau_H)
    print("Angular frequency:", Omega)
    print("Eigenvalues:", 1j*Omega, -1j*Omega)
    print("Transversality:", transversality)

    # Validate the frozen-weight linearized system with a finer step.
    delta = min(0.005, 0.05*tau_H)
    h_test = min(h, 0.001, (tau_H-delta)/2)
    n_test = int(np.ceil(max(n*h, 30.0)/h_test))
    plot_hopf(w1_star, w2_star, tau_H, eta, h_test, n_test,
              delta=delta, x0=1e-6, frozen=True)


# HOPF SELF-CONSISTENCY: tau_H(w*(tau)) vs tau
def hopf_selfconsistency(S0, h, n, eta, taus):

    tau_H = np.full(len(taus), np.nan)

    for i, tau in enumerate(taus):

        weights = learned_weights(S0, h, n, eta, tau)
        if weights is not None:
            tau_H[i] = hopf_delay(*weights)[0]

        print(f'tau = {tau:.4f} -> tau_H = {tau_H[i]:.4f}')

    # Self-consistent crossing: tau_H(tau) = tau
    diff = tau_H - taus
    for i in range(1, len(taus)):
        if np.isfinite(diff[i-1]) and np.isfinite(diff[i]) and diff[i-1]*diff[i] < 0:
            print(f'Self-consistent crossing between tau = {taus[i-1]:.4f} and {taus[i]:.4f}')

    plot_hopf_selfconsistency(taus, tau_H, eta)

    return tau_H

# HOPF SELF-CONSISTENCY FOR MULTIPLE LEARNING RATES
def hopf_multiple_eta(S0, h, n, etas, taus):
    results = []
    statuses = []
    for eta in etas:
        print(f"\n--- HOPF ANALYSIS: eta={eta} ---")
        tau_H = np.full(len(taus), np.nan)
        status = np.zeros(len(taus), dtype=int)
        for i, tau in enumerate(taus):
            weights = learned_weights(S0, h, n, eta, tau)
            if weights is not None:
                status[i] = 1  # equilibrium reached; threshold unavailable
                tau_H[i], Omega, crossing = hopf_delay(*weights)
                if np.isfinite(tau_H[i]):
                    status[i] = 2  # valid threshold
            print(f"tau={tau:.5f} -> tau_H={tau_H[i]:.6f}, status={status[i]}")

        diff = tau_H - taus
        for i in range(1, len(taus)):
            if np.isfinite(diff[i-1:i+1]).all() and diff[i-1]*diff[i] < 0:
                print(f"CROSSING CANDIDATE: eta={eta}, tau in [{taus[i-1]:.6f}, {taus[i]:.6f}]")
        valid = np.isfinite(diff)
        if valid.any():
            idx = np.nanargmin(np.abs(diff))
            print(f"Closest point: tau={taus[idx]:.6f}, tau_H={tau_H[idx]:.6f}, difference={diff[idx]:.6e}")
            print(f"Minimum signed difference: {np.min(diff[valid]):.6e}")
        else:
            print("No valid Hopf estimates.")
        print(f"Valid thresholds: {valid.sum()}/{len(taus)}")
        results.append((eta, taus.copy(), tau_H))
        statuses.append(status)

    np.savez('hopf_results.npz', etas=etas, taus=taus,
             tau_H=np.array([r[2] for r in results]),
             status=np.array(statuses), S0=S0, h=h, n=n)
    plot_hopf_multiple_eta(results)
    return results
