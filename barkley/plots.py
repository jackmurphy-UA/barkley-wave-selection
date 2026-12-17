"""Monochrome plots for the report. Rendering is headless."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from . import model, waves
from .patch import PROBE

STYLE = {
    "font.family": "STIXGeneral",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "mathtext.fontset": "stix",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.65,
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "black",
    "text.color": "black",
    "axes.axisbelow": True,
    "lines.linewidth": 1.4,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.titlelocation": "center",
    "axes.titlesize": 10.5,
    "axes.titleweight": "normal",
    "axes.titlecolor": "black",
    "pdf.fonttype": 42,
    "axes.labelpad": 3,
    "axes.titlepad": 7,
}


def finish(fig, root, name):
    fig.savefig(
        root / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"CreationDate": None},
    )
    if name == "branches":
        fig.savefig(
            root / "branches.png", dpi=200, bbox_inches="tight", pad_inches=0.04
        )
    plt.close(fig)


def label(ax, x, y, label, c, **opts):
    ax.text(x, y, label, color=c, fontsize=9.5, **opts)


def arr(ax, x, y, X, Y, c):
    ax.annotate(
        "",
        xy=(X, Y),
        xytext=(x, y),
        arrowprops={
            "arrowstyle": "-|>",
            "color": c,
            "lw": 1.4,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 11,
        },
    )


def dot(ax, x, y, open_=False):
    ax.scatter(
        x, y, fc="white" if open_ else "black", ec="black", lw=1.1, s=21, zorder=11
    )


@plt.rc_context(STYLE)
def equilibria(root):
    fig, ax = plt.subplots(figsize=(3.25, 2.15))
    q = np.linspace(0, 2, 501)
    ax.plot(q, 2 - model.R + model.A * (q - 1) ** 2, color="black")
    ax.plot([0, 0], [0.7, 2.16], color="black")
    ax.plot(q, 1 + 1 / (1 + 2 * q), color="black", ls="--")
    ax.set(
        xlim=(-0.065, 2.04),
        ylim=(0.7, 2.15),
        xlabel="Intensity  $Q$",
        ylabel="Velocity  $U$",
        xticks=[0, 0.5, 1, 1.5, 2],
        yticks=[0.8, 1.2, 1.6, 2.0],
    )
    for x, y, dx, dy, name in [
        (0, 2, 0.08, 0.02, "$L$"),
        (model.MIDDLE[0], model.MIDDLE[2], 0.085, 0.04, "$M$"),
        (model.TURBULENT[0], model.UB, 0.057, -0.16, "$T$"),
    ]:
        dot(ax, x, y)
        label(ax, x + dx, y + dy, name, "black")
    label(ax, 0.78, 1.48, "$g=0$", "black")
    label(ax, 0.37, 0.925, "$f=0$", "black")
    finish(fig, root, "equilibria")


@plt.rc_context(STYLE)
def profiles(root, solutions):
    fig, (ax, ay) = plt.subplots(
        1, 2, figsize=(7.25, 2.23), gridspec_kw={"wspace": 0.33}
    )
    ax.set(
        title="(a)  Two connecting orbits",
        xlim=(1.19, 2.05),
        ylim=(-0.10, 2.12),
        xticks=[1.25, 1.5, 1.75, 2],
        xlabel="Velocity  $U$",
        ylabel="Intensity  $Q$",
    )
    ay.set(
        title="(b)  Recovery beyond each jump",
        xlim=(0, 440),
        ylim=(1.18, 2.05),
        xlabel=r"Distance from the jump  $\xi$",
        ylabel="Velocity  $U$",
        yticks=[1.2, 1.4, 1.6, 1.8, 2],
    )
    for front in (True, False):
        color = "black"
        sol, r = solutions[front]
        t = np.linspace(0, 1, 2201)
        y = sol.sol(t)
        q = np.r_[y[0, ::-1], y[3, 1:]]
        u = np.r_[y[2, ::-1], y[5, 1:]]
        ax.plot(u, q, color=color, ls="-" if front else "--")
        ay.plot(r(t), y[5], color=color, ls="-" if front else "--")
        for index in [np.argmin(abs(q - 0.75)), np.argmin(abs(u - 1.63))]:
            j = index
            k = np.flatnonzero(
                (np.hypot((u - u[j]) / 0.85, (q - q[j]) / 2.2) > 0.06)
                & (np.arange(len(u)) > j)
            )[0]
            arr(ax, u[j], q[j], u[k], q[k], color)
    dot(ax, 2, 0)
    dot(ax, model.UB, model.TURBULENT[0])
    label(ax, 1.928, 0.115, "$L$", "black")
    label(ax, 1.215, 1.745, "$T$", "black")
    label(ax, 1.49, 1.39, "Front", "black")
    label(ax, 1.50, 0.16, "Back", "black")
    label(ay, 310, 1.82, "Back", "black")
    label(ay, 310, 1.30, "Front", "black")
    finish(fig, root, "profiles")


@plt.rc_context(STYLE)
def branches(root, d, s, ds, sp, sing, gap):
    d0, s0 = waves.D0, waves.S0
    fig, (ax, ay) = plt.subplots(
        1, 2, figsize=(7.35, 2.43), gridspec_kw={"wspace": 0.36}
    )
    for j in range(2):
        c = "black"
        ax.plot(ds, sing[:, j], ls="--", color=c, lw=1.05)
        ax.plot(ds, sp[:, j], color=c)
    ax.set(
        title="(a)  Selected speeds",
        xlabel="Diffusion  $D$",
        ylabel="Wave speed  $s$",
        ylim=(0.651, 0.682),
        xlim=(0.122, 0.134),
        xticks=[0.122, 0.126, 0.130, 0.134],
    )
    ay.set(
        title="(b)  Difference in speeds",
        xlabel="Diffusion  $D$",
        ylabel=r"$10^3\,(s_b-s_f)$",
        xlim=(0.122, 0.134),
        ylim=(-22, 26),
        xticks=[0.122, 0.126, 0.130, 0.134],
    )
    ay.axhline(0, color="black", lw=0.75)
    ay.plot(ds, 1000 * (sing[:, 1] - sing[:, 0]), color="black", ls="--", lw=1.3)
    ay.plot(ds, 1000 * (sp[:, 1] - sp[:, 0]), color="black")
    for panel in (ax, ay):
        panel.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    dot(ax, d, s)
    dot(ax, d0, s0, True)
    label(ax, 0.1316, 0.678, "Back", "black")
    label(ax, 0.1297, 0.6568, "Front", "black")
    dot(ay, d, 0)
    dot(ay, d0, 0, True)
    ay.plot([d0, d0], [0, (1000 * gap)], color="black", lw=1.05)
    ay.scatter(d0, (1000 * gap), color="black", s=15, zorder=10)
    label(ay, 0.12685, 10.4, f"{1000 * gap:.3f}", "black")
    label(ay, d0 - 0.0002, -5.2, "$D_0$", "black")
    label(ay, d - 0.00085, 2.3, "$D_*$", "black")
    ay.legend(
        handles=[
            plt.Line2D([], [], color="black", label=r"$\varepsilon=0.01$"),
            plt.Line2D([], [], color="black", lw=1.3, ls="--", label="Singular limit"),
        ],
        loc="lower right",
        handlelength=1.9,
        borderpad=0.12,
    )
    finish(fig, root, "branches")


@plt.rc_context(STYLE)
def patch(root, x, t, q, u):
    fig, (ax, ay) = plt.subplots(
        1, 2, figsize=(7.35, 1.72), gridspec_kw={"wspace": 0.26}
    )
    i = np.argmin(abs(t - 34))
    j = np.argmin(abs(x - PROBE))
    ax.set(
        title="(a)  Spatial profile at $t=34$",
        xlim=(10, 122),
        xticks=[20, 40, 60, 80, 100, 120],
        xlabel="Position  $x$",
        ylabel="Field value",
    )
    ay.set(title="(b)  Probe at $x=60$", xlim=(0, 80), xlabel="Time  $t$")
    ax.axvline(60, color="black", ls=":", lw=1)
    ay.axvline(34, color="black", ls=":", lw=1)
    for panel, z, Q, U in [(ax, x, q[i], u[i]), (ay, t, q[:, j], u[:, j])]:
        panel.set(ylim=(-0.10, 2.17), yticks=[0, 1, 2])
        panel.plot(z, Q, color="black")
        panel.plot(z, U, color="black", ls="--")
    label(ax, 47, 2.01, "$q$", "black")
    label(ax, 74, 1.14, "$u$", "black")
    label(ay, 28, 1.88, "$q$", "black")
    label(ay, 24, 1.12, "$u$", "black")
    finish(fig, root, "patch")
