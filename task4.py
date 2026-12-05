from rk4_solver import *
from plots import *

import random
import numpy as np
from math import log, sqrt

def task4_experiment(S0, h, n, taus, fixed_eta):
        results = []

        for tau in taus:

            t, lambd, lambda_est = lyapunov_exp(S0, tau, fixed_eta, h, n)
            results.append((tau, t, lambd))

            print(f'Tau = {tau}: lambda_est = {lambda_est:.6f}')

        plot_lyapunov_exp(results, fixed_eta)


def limit_cycle_experiment(S0, h, n, eta, taus):


    for tau in taus:

        t, S = rk4_solver(S0.copy(), n, h, tau, eta)

        if not np.all(np.isfinite(S)):
            print(f'Tau = {tau:.6f}: Overflow')
            continue

        x = S[:, 0]

        A1 = np.max(np.abs(x[int(0.6*n):int(0.8*n)]))
        A2 = np.max(np.abs(x[int(0.8*n):]))

        print(f'Tau = {tau:.6f}: A1 = {A1:.6f}, A2 = {A2:.6f}')

def lyapunov_exp(S0, tau, eta=0.1, h=0.01, n=3000, delta=1e-4):


    S0_prima = S0.copy()
    S0_prima[0] += delta

    t1, S1 = rk4_solver(np.array(S0), n, h, tau, eta)
    t2, S2 = rk4_solver(np.array(S0_prima), n, h, tau, eta)

    d = get_distance(S1, S2)
    d0 = d[0]

    lambd = []

    for i in range(1, len(d)):

        if d[i] <= 0 or not np.isfinite(d[i]):
            lambd.append(np.nan)
        else:
            l = log(d[i] / d0) / t1[i]
            lambd.append(l)

    # Finite-time estimate at the end of the simulation
    lambda_est = lambd[-1]

    return t1[1:], lambd, lambda_est

def get_distance(S1, S2):

    x1 = S1[:, 0]
    v1 = S1[:, 1]
    w11 = S1[:, 2]
    w21 = S1[:, 3]

    x2 = S2[:, 0]
    v2 = S2[:, 1]
    w12 = S2[:, 2]
    w22 = S2[:, 3]

    distance = []

    for i in range(len(x1)):

        d = sqrt((x1[i] - x2[i])**2 + (v1[i] - v2[i])**2 + (w11[i] - w12[i])**2 + (w21[i] - w22[i])**2 )

        distance.append(d)

    return distance

def run(S0):
    h = 0.01
    n = 3000
    eta = 0.1

    # Phase portraits: candidate regimes near the stability boundary
    for tau in [0.01, 0.20715, 0.21]:
        t, S = rk4_solver(S0.copy(), n, h, tau, eta)
        phase_portrait(S, tau, eta, False, False)

    # Finite-time Lyapunov estimates
    taus = [0.01, 0.1, 0.207, 0.2075, 0.208, 0.21]
    task4_experiment(S0, h, n, taus, eta)

    # Limit-cycle amplitude test
    n = 10000
    taus = np.linspace(0.2071, 0.2072, 11)
    limit_cycle_experiment(S0, h, n, eta, taus)
