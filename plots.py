# LIBRARIES
import matplotlib
from matplotlib.colors import TwoSlopeNorm ,ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np

# PLOT SIMULATION RESULTS
def plot_results(t, S, tau, eta, en_tau, en_eta):

    plt.figure(figsize=(10, 5))

    plt.plot(t, S[:, 0], label="x")
    plt.plot(t, S[:, 1], label="v")
    plt.plot(t, S[:, 2], label="w1")
    plt.plot(t, S[:, 3], label="w2")

    plt.xlabel("Time")
    plt.ylabel("State variables")

    if en_tau:
        plt.title(rf'State variables with $\tau = {tau}$ controller delay')
    elif en_eta:
        plt.title(rf'State variables with $\eta = {eta}$ learning rate')
    else:
        plt.title(rf'State variables with $\tau = {tau}$ and $\eta = {eta}$')

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    return 0

# plot phase portrait x vs v - not respect to t
def phase_portrait(S, tau, eta, en_tau, en_eta):

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(S[:, 0], S[:, 1], color='royalblue')

    ax[0].set_xlabel(r'$x$')
    ax[0].set_ylabel(r'$v$')
    ax[0].set_title('Physical phase portrait')
    ax[0].grid()

    ax[1].plot(S[:, 2], S[:, 3], color='darkorange')

    ax[1].set_xlabel(r'$w_1$')
    ax[1].set_ylabel(r'$w_2$')
    ax[1].set_title('Weight trajectory')
    ax[1].grid()

    if en_tau:
        fig.suptitle(rf'Phase space with $\tau = {tau}$')
    elif en_eta:
        fig.suptitle(rf'Phase space with $\eta = {eta}$')
    else:
        fig.suptitle(rf'Phase space with $\tau = {tau}$ and $\eta = {eta}$')

    plt.tight_layout()
    plt.show()

    return 0

# COUNTOUR PLOTS
def plot_per_var(record_aux, t, en_tau):
    if en_tau:
        tau = np.array([r[0] for r in record_aux])
    
        T, Tau = np.meshgrid(t, tau)
        variables = [r'$x$', r'$v$', r'$w_1$', r'$w_2$']

        for i, var in enumerate(variables):

            Z = np.array([r[1][:, i] for r in record_aux])

            fig, ax = plt.subplots(figsize=(12, 5))

            zmax = max(np.max(np.abs(Z)), 1e-12)

            contour = ax.contourf(
                T, Tau, Z,
                levels=np.linspace(-zmax, zmax, 101),
                cmap='RdBu_r',
                norm=TwoSlopeNorm(vmin=-zmax, vcenter=0, vmax=zmax)
            )

            ax.set_xlabel(r'Time $t$')
            ax.set_ylabel(r'Delay $\tau$')
            ax.set_title(rf'{var} evolution with time and delay')

            fig.colorbar(contour, ax=ax, label=var)

            plt.tight_layout()
            plt.show()
    else:
        eta = np.array([r[0] for r in record_aux])
    
        T, Eta = np.meshgrid(t, eta)
        variables = [r'$x$', r'$v$', r'$w_1$', r'$w_2$']

        for i, var in enumerate(variables):

            Z = np.array([r[1][:, i] for r in record_aux])

            fig, ax = plt.subplots(figsize=(12, 5))

            zmax = max(np.max(np.abs(Z)), 1e-12)

            contour = ax.contourf(
                T, Eta, Z,
                levels=np.linspace(-zmax, zmax, 101),
                cmap='RdBu_r',
                norm=TwoSlopeNorm(vmin=-zmax, vcenter=0, vmax=zmax)
            )

            ax.set_xlabel(r'Time $t$')
            ax.set_ylabel(r'Learning Rate $\eta$')
            ax.set_title(rf'{var} evolution with time and learning rate')

            fig.colorbar(contour, ax=ax, label=var)

            plt.tight_layout()
            plt.show()


    return 0

# PLOT STABILITY DIAGRAM
def plot_stability(tau, eta, stability, critical_tau):

    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap

    Tau, Eta = np.meshgrid(tau, eta)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Continuous amplitude representation
    contour = ax.contourf(
        Tau, Eta,
        np.ma.masked_invalid(stability),
        levels=100,
        cmap='viridis'
    )

    # Numerical overflow region
    overflow = np.ma.masked_where(
        np.isfinite(stability),
        np.ones_like(stability)
    )

    ax.pcolormesh(
        Tau, Eta,
        overflow,
        shading='nearest',
        cmap=ListedColormap(['lightgray'])
    )

    # Estimated critical boundary
    ax.plot(
        critical_tau, eta,
        color='red',
        linestyle='--',
        linewidth=2,
        label='Estimated critical boundary'
    )

    ax.set_facecolor('#440154')
    ax.set_xlim(tau.min(), tau.max())
    ax.set_ylim(eta.min(), eta.max())

    ax.set_xlabel(r'Sensor delay $\tau$')
    ax.set_ylabel(r'Learning rate $\eta$')
    ax.set_title('Stability diagram')

    fig.colorbar(
        contour, ax=ax,
        label=r'Maximum residual amplitude $|x|$'
    )

    handles, labels = ax.get_legend_handles_labels()

    handles.append(
        Patch(
            facecolor='lightgray',
            label='Numerical overflow'
        )
    )

    ax.legend(handles=handles, loc='upper right')

    plt.tight_layout()
    plt.show()

def plot_lyapunov_exp(results, eta):

    plt.figure(figsize=(10, 5))

    for tau, t, lambd in results:
        plt.plot(t, lambd, label=fr'$\tau={tau}$')

    plt.axhline(0, color='black', linestyle='--')

    plt.xlabel(r'Time $t$')
    plt.ylabel(r'$\lambda(t)$')
    plt.title(fr'Lyapunov estimation with $\eta={eta}$')

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

