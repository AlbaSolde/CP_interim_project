# LIBRARIES
from matplotlib.colors import TwoSlopeNorm, ListedColormap, BoundaryNorm, LogNorm
from matplotlib.ticker import LogFormatterMathtext
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from rk4_solver import *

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
def phase_portrait(S, tau, eta, en_tau, en_eta, complete=True):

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

    if not complete:
        fig.text(0.5, 0.01, 'Finite trajectory before numerical failure', ha='center')
    plt.tight_layout(rect=(0, 0.04, 1, 1))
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

            Z = np.ma.masked_invalid(Z)
            zmax = max(float(np.max(np.abs(Z.compressed()))) if Z.count() else 0.0, 1e-12)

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

            Z = np.ma.masked_invalid(Z)
            zmax = max(float(np.max(np.abs(Z.compressed()))) if Z.count() else 0.0, 1e-12)

            contour = ax.contourf(
                T, Eta, Z,
                levels=np.linspace(-zmax, zmax, 101),
                cmap='RdBu_r',
                norm=TwoSlopeNorm(vmin=-zmax, vcenter=0, vmax=zmax)
            )

            ax.set_xlabel(r'Time $t$')
            ax.set_ylabel(r'Learning Rate $\eta$')
            ax.set_yscale('log')
            ax.set_title(rf'{var} evolution with time and learning rate')

            fig.colorbar(contour, ax=ax, label=var)

            plt.tight_layout()
            plt.show()


    return 0

# PLOT STABILITY DIAGRAM
def plot_stability(tau, eta, stability, critical_tau, critical_eta=None, tol=1e-3):

    Tau, Eta = np.meshgrid(tau, eta)

    fig, ax = plt.subplots(figsize=(10, 6))

    vmin = 1e-8
    vmax = 1e2

    # Mask numerical failures and clip extreme values
    Z = np.ma.masked_invalid(stability)
    Z = np.ma.clip(Z, vmin, vmax)

    # Colormap
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('lightgray')

    # Residual amplitude
    mesh = ax.contourf(
        Tau, Eta, Z,
        levels=np.geomspace(vmin, vmax, 150),
        cmap='viridis',
        norm=LogNorm(vmin=vmin, vmax=vmax),
        corner_mask=True
    )

    ax.set_facecolor('lightgray')

    # Stability classification
    stable = np.isfinite(stability) & (stability < tol)

    # Single critical boundary
    ax.contour(
        Tau, Eta,
        stable.astype(float),
        levels=[0.5],
        colors='black',
        linestyles='--',
        linewidths=1.8
    )

    # Axis configuration
    ax.set_yscale('log')
    ax.set_xlim(tau.min(), 0.3)
    ax.set_ylim(eta.min(), eta.max())

    ax.set_xticks(np.arange(0.05, 0.31, 0.05))
    ax.set_yticks(10.0**np.arange(-2, 5))

    ax.set_xlabel(r'Sensor delay $\tau$', fontsize=12)
    ax.set_ylabel(r'Learning rate $\eta$', fontsize=12)
    ax.set_title('Stability diagram', fontsize=14)

    # Colorbar
    cbar = fig.colorbar(
        mesh,
        ax=ax,
        pad=0.03,
        ticks=10.0**np.arange(-8, 3, 2),
        format=LogFormatterMathtext()
    )

    cbar.set_label(
        r'Maximum residual amplitude $A(\eta,\tau)$',
        fontsize=11
    )

    # Legend
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0], [0],
            color='black',
            linestyle='--',
            linewidth=1.8,
            label='Estimated stability boundary'
        ),
        Patch(
            facecolor='lightgray',
            edgecolor='gray',
            label='Numerical failure'
        )
    ]

    ax.legend(handles=handles, loc='upper right')

    plt.tight_layout()
    plt.show()

def _plot_task4_lyapunov(results, fixed, varying_tau):
    fig, ax = plt.subplots(figsize=(10, 5))
    for value, t, lambd in results:
        symbol = r'\tau' if varying_tau else r'\eta'
        ax.plot(t, lambd, label=rf'${symbol}={value:.8g}$')
    ax.axhline(0, color='black', linestyle='--')
    ax.set_xlabel(r'Time $t$')
    ax.set_ylabel(r'$\lambda(t)$')
    symbol = r'\eta' if varying_tau else r'\tau'
    ax.set_title(rf'Finite-time Lyapunov estimation with ${symbol}={fixed:g}$')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_lyapunov_exp(results, eta):
    _plot_task4_lyapunov(results, eta, True)


def plot_lyapunov_exp_eta(results, tau):
    _plot_task4_lyapunov(results, tau, False)


# HOPF plot
def plot_hopf(w1_star, w2_star, tau_H, eta, h, n, delta=0.005, x0=1e-4, frozen=False):

    S_eq = np.array([x0, 0, w1_star, w2_star])
    taus = [tau_H - delta, tau_H, tau_H + delta]

    plt.figure(figsize=(10, 5))

    for tau_test in taus:

        if tau_test < h:
            raise ValueError("Hopf validation requires tau >= h")
        t, S = rk4_solver(S_eq.copy(), n, h, tau_test, 0.0 if frozen else eta)
        plt.plot(t, S[:, 0], label=rf'$\tau = {tau_test:.6f}$')

    plt.xlabel('Time (s)')
    plt.ylabel('Angular displacement $x(t)$')
    plt.title(rf'Local stability around the Hopf point ($\eta_{{train}}={eta:g}$)')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

# HOPF SELF-CONSISTENCY plot
def plot_hopf_selfconsistency(taus, tau_H, eta):

    plt.figure(figsize=(8, 5))
    plt.plot(taus, tau_H, 'o-', label=r'$\tau_H(w^*(\tau))$')
    plt.plot(taus, taus, '--', color='k', label=r'$\tau_H=\tau$')
    plt.xlabel(r'Sensor delay $\tau$')
    plt.ylabel(r'Hopf delay $\tau_H$')
    plt.title(rf'Hopf self-consistency, $\eta={eta}$')
    plt.legend()
    plt.grid()
    plt.show()

# HOPF SELF-CONSISTENCY FOR MULTIPLE LEARNING RATES
def plot_hopf_multiple_eta(results):
    for distance in (False, True):
        fig, ax = plt.subplots(figsize=(9, 6))
        for eta, taus, tau_H in results:
            ax.plot(taus, tau_H - taus if distance else tau_H,
                    linewidth=1.8, label=rf'$\eta={eta:g}$')
        if distance:
            ax.axhline(0, color='black', linestyle='--', label='Hopf threshold')
            ax.set_ylabel(r'$\Delta_H=\tau_H-\tau$')
            ax.set_title('Distance to the local Hopf threshold')
        else:
            taus = results[0][1]
            ax.plot(taus, taus, '--', color='black', label=r'$\tau_H=\tau$')
            ax.set_ylabel(r'Hopf delay $\tau_H$')
            ax.set_title('Hopf self-consistency')
        ax.set_xlabel(r'Sensor delay $\tau$')
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        plt.show()


# TASK 4 ADDITIONAL DIAGNOSTICS

def plot_task4_scan(records, fixed, varying_tau, bracket, tol=1e-3):
    fig, ax = plt.subplots(figsize=(9, 5))
    values = np.array([r[0] for r in records])
    A = np.array([r[1] for r in records])
    ax.plot(values, np.maximum(A, 1e-14), '.-', label='Residual amplitude')
    failed = np.array([r[2] == 'numerical_failure' for r in records])
    if failed.any():
        ax.plot(values[failed], np.full(failed.sum(), 0.97), 'x', color='gray',
                transform=ax.get_xaxis_transform(), label='Numerical failure')
    ax.axhline(tol, color='black', linestyle='--', label='Residual tolerance')
    if bracket:
        ax.axvspan(*bracket, color='orange', alpha=0.25, label='Refined transition bracket')
    ax.set_yscale('log')
    if not varying_tau:
        ax.set_xscale('log')
    ax.set_xlabel(r'Sensor delay $\tau$' if varying_tau else r'Learning rate $\eta$')
    ax.set_ylabel(r'Residual amplitude $A$')
    symbol = r'\eta' if varying_tau else r'\tau'
    ax.set_title(rf'Boundary scan, ${symbol}={fixed:g}$')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_amplitude_test(records, fixed, varying_tau):
    fig, ax = plt.subplots(figsize=(9, 5))
    values = np.array([r[0] for r in records])
    for i, label in [(1, r'$A_1$ (60--80% of T)'), (2, r'$A_2$ (80--100% of T)')]:
        A = np.array([r[i] for r in records])
        ax.plot(values, np.maximum(A, 1e-14), 'o-', label=label)
    failed = np.array([not r[3] for r in records])
    if failed.any():
        ax.plot(values[failed], np.full(failed.sum(), 0.97), 'x', color='gray',
                transform=ax.get_xaxis_transform(), label='Numerical failure')
    ax.set_yscale('log')
    ax.set_xlabel(r'Sensor delay $\tau$' if varying_tau else r'Learning rate $\eta$')
    ax.set_ylabel('Maximum angular amplitude')
    symbol = r'\eta' if varying_tau else r'\tau'
    ax.set_title(rf'Late-time amplitude test, ${symbol}={fixed:g}$')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
