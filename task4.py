import numpy as np
from rk4_solver import rk4_solver
from plots import (phase_portrait, plot_lyapunov_exp, plot_lyapunov_exp_eta,
                   plot_task4_scan, plot_amplitude_test)


def simulate(S0, h, n, tau, eta):
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        t, S = rk4_solver(np.array(S0, dtype=float, copy=True), n, h, tau, eta)
    t, S = np.asarray(t), np.asarray(S)
    bad = np.flatnonzero(~np.all(np.isfinite(S), axis=1))
    end = int(bad[0]) if bad.size else len(S)
    complete = end == len(S) and len(S) == n + 1
    return t[:end], S[:end], complete


def residual(S0, h, n, tau, eta, tol=1e-3):
    t, S, complete = simulate(S0, h, n, tau, eta)
    if not complete:
        return np.nan, 'numerical_failure'
    A = float(np.max(np.abs(S[int(0.8*n):, 0])))
    return A, 'stabilized' if A < tol else 'not_stabilized'


def get_distance(S1, S2):
    # hypot.reduce avoids overflow caused by squaring large finite values.
    with np.errstate(over='ignore', invalid='ignore'):
        return np.hypot.reduce(S1-S2, axis=1)


def lyapunov_exp(S0, tau, eta=0.1, h=0.01, n=3000, delta=1e-4):
    S0_prima = np.array(S0, dtype=float, copy=True)
    S0_prima[0] += delta
    t1, S1, ok1 = simulate(S0, h, n, tau, eta)
    t2, S2, ok2 = simulate(S0_prima, h, n, tau, eta)
    m = min(len(t1), len(t2))
    t = t1[:m]
    d = get_distance(S1[:m], S2[:m])
    lambd = np.full(max(m-1, 0), np.nan)
    if m > 1 and d[0] > 0 and np.isfinite(d[0]):
        valid = (d[1:] > 0) & np.isfinite(d[1:]) & (t[1:] > 0)
        lambd[valid] = (np.log(d[1:][valid])-np.log(d[0]))/t[1:][valid]
    estimate = lambd[-1] if ok1 and ok2 and lambd.size else np.nan
    return t[1:], lambd, estimate


def parameters(value, fixed, varying_tau):
    return (value, fixed) if varying_tau else (fixed, value)


def scan_boundary(S0, h, n, values, fixed, varying_tau, tol=1e-3):
    records = []
    for value in values:
        tau, eta = parameters(value, fixed, varying_tau)
        A, status = residual(S0, h, n, tau, eta, tol)
        records.append((float(value), A, status))
    # First observed transition; no assumption of global monotonicity.
    brackets = [(a[0], b[0]) for a, b in zip(records[:-1], records[1:])
                if a[2] == 'stabilized' and b[2] != 'stabilized']
    return records, brackets


def refine_boundary(S0, h, n, bracket, fixed, varying_tau, tol=1e-3):
    lo, hi = bracket
    # Local refinement by bisection; retains a stable/nonstable bracket.
    target = 1e-5 if varying_tau else 0.1
    for _ in range(30):
        if hi-lo <= target:
            break
        mid = (lo+hi)/2
        tau, eta = parameters(mid, fixed, varying_tau)
        _, status = residual(S0, h, n, tau, eta, tol)
        if status == 'stabilized':
            lo = mid
        else:
            hi = mid
    return lo, hi


def task4_experiment(S0, h, n, values, fixed, varying_tau=True):
    results = []
    for value in values:
        tau, eta = parameters(value, fixed, varying_tau)
        t, lambd, estimate = lyapunov_exp(S0, tau, eta, h, n)
        results.append((value, t, lambd))
        print(f'tau={tau:.8g}, eta={eta:.8g}: lambda(T)={estimate:.6g}', flush=True)
    if varying_tau:
        plot_lyapunov_exp(results, fixed)
    else:
        plot_lyapunov_exp_eta(results, fixed)
    return results


def limit_cycle_experiment(S0, h, n, eta, taus, varying_tau=True):
    # For varying_tau=False, eta is the fixed delay and taus contains learning rates.
    records = []
    for value in taus:
        tau, rate = parameters(value, eta, varying_tau)
        t, S, complete = simulate(S0, h, n, tau, rate)
        A1 = A2 = np.nan
        if complete:
            A1 = float(np.max(np.abs(S[int(0.6*n):int(0.8*n), 0])))
            A2 = float(np.max(np.abs(S[int(0.8*n):, 0])))
        records.append((value, A1, A2, complete))
        print(f'tau={tau:.8g}, eta={rate:.8g}: A1={A1:.6g}, A2={A2:.6g}, complete={complete}', flush=True)
    plot_amplitude_test(records, eta, varying_tau)
    return records


def run(S0, run_tau=True, run_eta=True, run_amplitude=True, run_step_check=True):
    h, n, tol = 0.01, 3000, 1e-3
    for varying_tau, enabled in [(True, run_tau), (False, run_eta)]:
        if not enabled:
            continue
        tag = 'tau' if varying_tau else 'eta'
        fixed = 0.1  # fixed eta in delay sweep; fixed tau in learning-rate sweep
        grid = (np.linspace(0.19, 0.23, 81) if varying_tau else
                np.unique(np.r_[np.geomspace(0.1, 1e4, 51), np.linspace(500, 2000, 100)]))
        print(f'\n--- VARYING {tag.upper()} ---', flush=True)
        records, brackets = scan_boundary(S0, h, n, grid, fixed, varying_tau, tol)
        print('Observed transition brackets:', brackets, flush=True)
        bracket = refine_boundary(S0, h, n, brackets[0], fixed, varying_tau, tol) if brackets else None
        if bracket:
            print(f'Empirical critical bracket: {bracket[0]:.10g} < {tag}_c <= {bracket[1]:.10g}', flush=True)
        else:
            print('No stabilized-to-not-stabilized transition found on grid.', flush=True)
        plot_task4_scan(records, fixed, varying_tau, bracket, tol=tol)
        values = ([0.01, 0.1, 0.2, 0.207, 0.2075, 0.208, 0.21] if varying_tau else [0.1, 100, 500, 1000, 1500])
        if bracket:
            values += list(bracket)
        values = sorted(set(values))
        for value in values:
            tau, eta = parameters(value, fixed, varying_tau)
            t, S, complete = simulate(S0, h, n, tau, eta)
            print(f'Phase portrait: tau={tau:.8g}, eta={eta:.8g}, complete={complete}', flush=True)
            phase_portrait(S, tau, eta, False, False,
                           complete=complete)
        task4_experiment(S0, h, n, values, fixed, varying_tau)
        if run_amplitude and bracket:
            lo, hi = bracket
            # Test a neighbourhood of the empirical boundary over T=100.
            width = max(hi-lo, 0.00005 if varying_tau else 1.0)
            samples = np.linspace(max(h if varying_tau else 0.001, lo-width), hi+width, 11)
            limit_cycle_experiment(S0, h, 10000, fixed, samples, varying_tau)
        if run_step_check and bracket:
            for value in bracket:
                tau, eta = parameters(value, fixed, varying_tau)
                for hs in [0.01, 0.005, 0.001]:
                    A, status = residual(S0, hs, round(30/hs), tau, eta, tol)
                    print(f'Step check: tau={tau:.8g}, eta={eta:.8g}, h={hs:g}, A={A:.6g}, {status}', flush=True)
