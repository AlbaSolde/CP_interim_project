import numpy as np

# GLOBAL CONSTANT VARIABLES
A = 1
L = 2
G = 9.80665
w0_SQ = G/L   
GAMMA = 0.1 
# ETA = 0.1

def f(t,S, Stau, ETA):

    # Actual vector state
    x, v, w1, w2 = S

    # -tau vector state 
    xtau, vtau, _, _ = Stau

    # Online adaptive linear controller
    u = - w1 * xtau - w2 * vtau

    dx = v
    dv = w0_SQ * x - GAMMA * v + u # w0_SQ*x - GAMMA*v - w1*x - w2*v
    dw1 = ETA * x * xtau
    dw2 = ETA * x * vtau

    return np.array([dx, dv, dw1, dw2], dtype = float)