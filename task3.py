from rk4_solver import *
from plots import *
from f import *
import numpy as np

def run(S0):
    h = 0.01
    n = 3000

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

    # Experiment 2: varying learning rate
    print('Experiment 2: varying eta with fixed tau at 0.05')
    tau = 0.05
    etas = [0.01, 0.05, 0.1, 0.5]
    for eta in etas:
        t, S = rk4_solver(S0.copy(), n, h, tau, eta)
        plot_results(t, S, tau, eta, False, True)
        phase_portrait(S, tau, eta, False, True)
    etas = np.linspace(0.01, 0.5, 100)
    sweep(S0, h, n, etas, tau, False)

    # Experiment 3: varying both parameters
    print('Experiment 3: stability diagram')
    taus = np.arange(1, 41) * h
    etas = np.linspace(0.01, 0.5, 20)
    stability = np.zeros((len(etas), len(taus)))
    for i, eta in enumerate(etas):
        for j, tau in enumerate(taus):
            t, S = rk4_solver(S0.copy(), n, h, tau, eta)
            stability[i, j] = np.max(np.abs(S[int(0.8*n):, 0]))
        print(f'Learning rate {i+1}/{len(etas)} completed')
    plot_stability(taus, etas, stability, critical_boundary(taus, etas, stability))

    # Hopf bifurcation
    eta = 0.1
    tau = 0.2
    hopf_experiment(S0, h, n, eta, tau)
    taus = np.linspace(0.01, 0.20, 30)
    hopf_selfconsistency(S0, h, n, eta, taus)


def sweep(S0, h, n, values, fixed, varying_tau):
    records = []
    for value in values:
        tau, eta = (value, fixed) if varying_tau else (fixed, value)
        t, S = rk4_solver(S0.copy(), n, h, tau, eta)
        records.append((value, S))
    plot_per_var(records, t, varying_tau)


# find critical boundary
def critical_boundary(taus, etas, stability, tol=1e-3):

    critical_tau = np.full(len(etas), np.nan)

    for i in range(len(etas)):
        for j in range(1, len(taus)):

            if (stability[i, j-1] < tol and
                (stability[i, j] >= tol or
                 not np.isfinite(stability[i, j]))):

                critical_tau[i] = (taus[j-1] + taus[j]) / 2

                break

    return critical_tau

# HOPF BIFURCATION
def learned_weights(S0, h, n, eta, tau, tol=1e-3):

    t, S = rk4_solver(S0.copy(), n, h, tau, eta)

    if not np.all(np.isfinite(S)) or np.max(np.abs(S[-1, :2])) > tol:
        return None # None if learning did not converge to equilibrium

    return S[-1, 2], S[-1, 3]


# HOPF DELAY FOR A GIVEN PAIR OF WEIGHTS
# returns tau_H, Omega and d Re(lambda)/d tau at tau_H (nan if no crossing exists)
def hopf_delay(w1, w2):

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
            if np.isnan(best[0]) or tau_H < best[0]:
                best = (tau_H, Omega, dlam_dtau.real)

    return best


# HOPF BIFURCATION: single tau
def hopf_experiment(S0, h, n, eta, tau):

    print("\n--- HOPF BIFURCATION ---")

    weights = learned_weights(S0, h, n, eta, tau)
    if weights is None:
        print("Equilibrium not reached.")
        return

    w1_star, w2_star = weights
    tau_H, Omega, transversality = hopf_delay(w1_star, w2_star)

    print("w1*, w2*:", w1_star, w2_star)
    print("Hopf delay:", tau_H)
    print("Angular frequency:", Omega)
    print("Eigenvalues:", 1j*Omega, -1j*Omega)
    print("Transversality:", transversality)

    plot_hopf(w1_star, w2_star, tau_H, eta, h, n)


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