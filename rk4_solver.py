from f import *
import numpy as np

def interpolate(s_record, i_tau):

    # if delayed time is not yet recorded return initial state 
    if i_tau <= 0:
        return s_record[0]

    # round down
    j = int(i_tau)
    # difference
    alpha = i_tau - j

    # if the requested state is the last available one, return last recorded state
    if j == len(s_record)-1:
        return s_record[j]

    # interpolation
    return (1-alpha)*s_record[j] + alpha*s_record[j+1]


def get_delayed_state(s_record, t, tau, h):

    # delayed indices for each RK4 stage
    i_tau1 = (t-tau)/h
    i_tau2 = (t+h/2-tau)/h
    i_tau4 = (t+h-tau)/h

    # interpolate delayed states
    Stau1 = interpolate(s_record, i_tau1)
    Stau2 = interpolate(s_record, i_tau2)
    Stau4 = interpolate(s_record, i_tau4)

    return Stau1, Stau2, Stau4


def rk4_solver(S, n, h, tau, eta):

    t = 0  # Init time

    # t, S records
    t_record = [t]
    s_record = [S]

    for i in range(n):
        
        if tau < 0 or (0 < tau < h):
            raise ValueError("tau must be 0 or >= h")

        elif tau == 0: # if no dalay 
            k1 = f(t,S,S, eta)
            k2 = f(t+h/2, S + k1*h/2, S + k1*h/2, eta)
            k3 = f(t+h/2, S + k2*h/2, S + k2*h/2, eta)
            k4 = f(t+h, S + k3*h, S + k3*h, eta)
            
        else:
            # Get the delayed states for each rk4 step
            Stau1, Stau2, Stau4 = get_delayed_state(s_record, t, tau, h)  # State with tau delay
                
            # Steps
            k1 = f(t,S,Stau1, eta)
            k2 = f(t+h/2, S + k1*h/2, Stau2, eta)
            k3 = f(t+h/2, S + k2*h/2, Stau2, eta)
            k4 = f(t+h, S + k3*h, Stau4, eta)

        # Update
        S = S + h*(k1 + 2*k2 + 2*k3 + k4)/6
        t = t + h

        # Save time and state
        t_record.append(t)
        s_record.append(S)

    return np.array(t_record, dtype = float), np.array(s_record, dtype = float)
