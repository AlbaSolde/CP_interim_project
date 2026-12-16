import numpy as np
from rk4_solver import rk4_solver
from plots import phase_portrait, plot_lyapunov_exp

def simulate(S0, h, n, tau, eta):
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        t, S = rk4_solver(np.array(S0, dtype=float, copy=True), n, h, tau, eta)
    t, S = np.asarray(t), np.asarray(S)
    bad = np.flatnonzero(~np.all(np.isfinite(S), axis=1))
    end = int(bad[0]) if bad.size else len(S)
    complete = end == len(S) and len(S) == n + 1
    return t[:end], S[:end], complete


def get_distance(S1, S2):
    # hypot.reduce avoids overflow caused by squaring large finite values.
    with np.errstate(over='ignore', invalid='ignore'):
        return np.hypot.reduce(S1-S2, axis=1)


def lyapunov_exp(S0, tau, eta=0.1, h=0.01, n=3000, delta=1e-4):
    S0_prima = np.array(S0, dtype=float, copy=True)
    S0_prima[0] += delta
    t1, S1, _ = simulate(S0, h, n, tau, eta)
    t2, S2, _ = simulate(S0_prima, h, n, tau, eta)
    m = min(len(t1), len(t2))
    t = t1[:m]
    d = get_distance(S1[:m], S2[:m])
    lambd = np.full(max(m-1, 0), np.nan)
    if m > 1 and d[0] > 0 and np.isfinite(d[0]):
        valid = (d[1:] > 0) & np.isfinite(d[1:]) & (t[1:] > 0)
        lambd[valid] = (np.log(d[1:][valid])-np.log(d[0]))/t[1:][valid]
    return t[1:], lambd

def run(S0):
    h, n, eta = 0.01, 3000, 0.1

    # Figures 8–10: stable, near-critical and divergent regimes.
    for tau in [0.1, 0.207, 0.2075]:
        t, S, complete = simulate(S0, h, n, tau, eta)
        phase_portrait(S, tau, eta, complete=complete)

    # Figure 11: finite-time Lyapunov estimates.
    taus = [0.01, 0.1, 0.2, 0.20495313, 0.20496094,
            0.207, 0.2075, 0.208, 0.21]
    results = []
    for tau in taus:
        t, lambd = lyapunov_exp(S0, tau, eta, h, n)
        results.append((tau, t, lambd))
    plot_lyapunov_exp(results, eta)
