# IMPORT FUNCTIONS FROM OTHER FILES
from rk4_solver import rk4_solver
from plots import *
from task4 import *
from task3 import *

# LIBRARIES
import random
import numpy as np


# SIMULATION WITH RK4
def simulate():

    # Initial state
    x0 = 0.1
    v0 = 0

    random.seed(7)
    w10 = random.uniform(-0.099, 0.099)
    w20 = random.uniform(-0.099, 0.099)

    S0 = np.array([x0, v0, w10, w20])

    print('Initial state S =', S0)

    # Simulation parameters
    h = 0.01
    n = 3000

    # Enable experiments
    enable_varying_tau = False
    enable_varying_eta = False
    enable_varying_tau_and_eta = False
    enable_lyapunov = False
    enable_hopf = False

    # Fixed parameters
    fixed_tau = 0.23
    fixed_eta = 0.1

    # Parameter ranges
    taus = [0.01, 0.1, 0.207, 0.2075, 0.208, 0.21]
    etas = [0.01, 0.05, 0.1, 0.5]


    # TASK 3 - HOPF BIFURCATION
    if enable_hopf:
        hopf_experiment(S0, h, n, fixed_eta, 0.2) # tau = 0.2 as reference!
        
        hopf_taus = np.linspace(0.01, 0.20, 30)
        hopf_selfconsistency(S0, h, n, fixed_eta, hopf_taus)

    # TASK 4 - LYAPUNOV EXPONENT
    elif enable_lyapunov:
        task4_experiment(S0, h, n, taus, fixed_eta)
        limit_cycle_experiment(S0, h, 10000, fixed_eta)  # a rang of taus is defined within the function

    # TASK 3 - EXPERIMENTS + PLOTS
    else:
        task3_experiments(S0, etas, taus, h, n, fixed_tau, fixed_eta, enable_varying_tau_and_eta, enable_varying_tau, enable_varying_eta)


def main():
    simulate()


if __name__ == "__main__":
    main()