from rk4_solver import *
from plots import *

# rangs used for TASK 3:
# For contour plots
# taus = np.linspace(0.01, 0.2, 50)
# etas = np.linspace(0.01, 0.5, 100)

# Used for experiment 3
# taus = np.arange(1, 41) * h
# etas = np.linspace(0.01, 0.5, 20)

def task3_experiments(S0, etas, taus, h, n, fixed_tau, fixed_eta, en_tau_eta, en_tau, en_eta):
    # TASK 3 - EXPERIMENT 3: VARYING BOTH TAU AND ETA
    if en_tau_eta:

        stability = np.zeros((len(etas), len(taus)))

        for i, eta in enumerate(etas):
            for j, tau in enumerate(taus):

                t, S = rk4_solver(S0.copy(), n, h, tau, eta)

                # Maximum residual amplitude of x
                stability[i, j] = np.max(np.abs(S[int(0.8*n):, 0]))

            print(f'Learning rate {i+1}/{len(etas)} completed')

        critical_tau = critical_boundary(taus, etas, stability)

        plot_stability(taus, etas, stability, critical_tau)

    # TASK 3 - EXPERIMENT 1: VARYING TAU
    elif en_tau:
        record_aux = []
        for tau in taus:

            t, S = rk4_solver(S0.copy(), n, h, tau, fixed_eta)

            if len(taus) <= 4:
                phase_portrait(S, tau, fixed_eta, en_tau, en_eta)

            record_aux.append([tau, S])

        if len(taus) > 4:
            plot_per_var(record_aux, t, en_tau)

    # TASK 3 - EXPERIMENT 2: VARYING ETA
    elif en_eta:
        record_aux = []
        for eta in etas:

            t, S = rk4_solver(S0.copy(), n, h, fixed_tau, eta)

            if len(etas) <= 4:
                plot_results(t, S, fixed_tau, eta, en_tau, en_eta)
                phase_portrait(S, fixed_tau, eta,en_tau, en_eta)

            record_aux.append([eta, S])

        if len(etas) > 4:
            plot_per_var(record_aux, t, en_tau)

    # Fixed values - single plot
    else: 
        t, S = rk4_solver(S0.copy(), n, h, fixed_tau, fixed_eta) 
        plot_results(t, S, fixed_tau, fixed_eta, en_tau, en_eta)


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

from rk4_solver import rk4_solver
from f import w0_SQ, GAMMA
import numpy as np


# HOPF BIFURCATION
def hopf_experiment(S0, h, n, eta, tau):

    t, S = rk4_solver(S0, n, h, tau, eta)

    w1_star = S[-1, 2]
    w2_star = S[-1, 3]

    print("\n--- HOPF BIFURCATION ---")
    print("Final state:", S)

    # Check if equilibrium reached
    if not np.all(np.isfinite(S)) or np.max(np.abs(S[-1, :2])) > 1e-3:
        print("Equilibrium not reached.")
        return

    # Characteristic polynomial in Omega^2
    coefficients = [1, 2*w0_SQ + GAMMA**2 - w2_star**2, w0_SQ**2 - w1_star**2]
    roots = np.roots(coefficients)

    # Search for positive real roots
    for z in roots:

        if np.isclose(z.imag, 0) and z.real > 0:

            Omega = np.sqrt(z.real)

            # Compute critical sensor delay
            ratio = ((Omega**2 + w0_SQ - 1j*GAMMA*Omega)/ (w1_star + 1j*w2_star*Omega))
            tau_H = (-np.angle(ratio) % (2*np.pi)) / Omega

            # Transversality condition
            lam = 1j * Omega

            Q = w1_star + w2_star * lam
            E = np.exp(-lam * tau_H)

            dlam_dtau = (lam * Q * E/ (2*lam + GAMMA + (w2_star - tau_H*Q)*E))

            print("\nCandidate Hopf delay:", tau_H)
            print("Angular frequency:", Omega)
            print("Eigenvalues:", lam, -lam)
            print("Transversality:", dlam_dtau.real)

            if dlam_dtau.real > 0:
                print("Crossing towards instability.")
            elif dlam_dtau.real < 0:
                print("Crossing towards stability.")
            else:
                print("Transversality condition not satisfied.")

    plot_hopf(w1_star, w2_star, tau_H, eta, h)


 # HOPF plot
def plot_hopf(w1_star, w2_star, tau_H, eta, h):
    
    S_eq = np.array([1e-4, 0, w1_star, w2_star])
    taus = [tau_H - 0.005, tau_H, tau_H + 0.005]

    plt.figure(figsize=(10, 5))

    for tau_test in taus:

        t, S = rk4_solver(S_eq.copy(), int(30/h), h, tau_test, eta)
        plt.plot(t, S[:, 0], label=f"tau = {tau_test:.6f}")

    plt.xlabel("Time (s)")
    plt.ylabel("Angular displacement x(t)")
    plt.title("Local stability around the Hopf point")
    plt.legend()
    plt.grid()
    plt.show()