"""Numerical experiments and machine-readable outputs for the paper."""

import csv
from pathlib import Path

import numpy as np

from . import model, waves
from .model import EPS, STATES
from .waves import BASE, D0, REFINED, S0


def write_rows(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def speeds(eps, mesh=BASE):
    """Solve at D0 and at the adjusted crossing for one response rate."""
    sf, sb = waves.pair(D0, eps, mesh)
    d, front, back = waves.crossing(eps, mesh)
    sigma_f, sigma_b, d1, s1 = waves.crossing_slopes()
    return {
        "epsilon": eps,
        "D0": D0,
        "s0": S0,
        "front_at_D0": sf,
        "back_at_D0": sb,
        "gap_at_D0": sb - sf,
        "D_star": d,
        "front_at_star": front,
        "back_at_star": back,
        "gap_at_star": back - front,
        "decrease_percent": 100 * (1 - d / D0),
        "sigma_front": sigma_f,
        "sigma_back": sigma_b,
        "D1": d1,
        "s1": s1,
        "predicted_gap": eps * (sigma_b - sigma_f),
        "predicted_D": D0 + eps * d1,
        "predicted_decrease_percent": -100 * eps * d1 / D0,
    }


def print_speeds(row):
    for name, value in row.items():
        print(f"{name:>30}  {value:.12g}")


def convergence():
    """Successive halvings at fixed mesh policy. Orders use unrounded D."""
    previous = None
    d1 = waves.crossing_slopes()[2]
    for eps in [EPS, EPS / 2, EPS / 4, EPS / 8]:
        d, sf, sb = waves.crossing(eps)
        predicted = D0 + d1 * eps
        error = abs(predicted - d)
        yield {
            "epsilon": eps,
            "D_star": d,
            "s_front": sf,
            "s_back": sb,
            "predicted_D": predicted,
            "abs_error": error,
            "scaled_error": error / eps**2,
            "order": "" if previous is None else np.log2(previous / error),
        }
        previous = error


def spectra(d, s):
    for label, state in STATES.items():
        for i, z in enumerate(model.spectrum(state, s, d, EPS)):
            yield {
                "state": label,
                "Q": state[0],
                "P": state[1],
                "U": state[2],
                "mode": i + 1,
                "real": z.real,
                "imag": z.imag,
            }


def run_shooting(output):
    from .shooting import shoot

    output.mkdir(parents=True, exist_ok=True)
    for front, name in [(True, "front"), (False, "back")]:
        x, y, reason = shoot(front)
        np.savetxt(
            output / f"shot_{name}.csv",
            np.column_stack((x, y.T)),
            delimiter=",",
            header="xi,Q,P,U",
            comments="",
        )
        print(f"{name}: {reason} at xi={x[-1]:.7f}")


def reproduce(output: Path):
    """Recompute each table and plot without reading the reference CSVs."""
    from . import patch, plots

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    reference = speeds(EPS, REFINED)
    print_speeds(reference)
    write_rows(output / "speeds.csv", [reference])
    d, s = reference["D_star"], reference["front_at_star"]
    print("Computing Tables 1-3...", flush=True)
    write_rows(output / "spectra.csv", spectra(d, s))
    rows = list(convergence())
    write_rows(output / "convergence.csv", rows)
    solutions = {}
    diagnostics = []
    for name, mesh, dc in [
        ("baseline", BASE, rows[0]["D_star"]),
        ("refined", REFINED, d),
    ]:
        for front, edge in [(True, "front"), (False, "back")]:
            sol, right = waves.solve_wave(dc, EPS, front, mesh)
            diagnostics.append(
                dict(
                    mesh=name,
                    edge=edge,
                    D_star=dc,
                    speed=sol.p[0],
                    left=-mesh.left,
                    right=mesh.right_scale / EPS,
                    tol=mesh.tol,
                    initial_nodes=mesh.nodes,
                    **waves.diagnostics(sol, front),
                )
            )
            if mesh == REFINED:
                solutions[front] = (sol, right)
                # Left half runs backward. Store one copy of the midpoint.
                xi = np.r_[-mesh.left * sol.x[::-1], right(sol.x[1:])]
                y = np.hstack((sol.y[:3, ::-1], sol.y[3:, 1:]))
                np.savetxt(
                    output / f"{edge}.csv",
                    np.column_stack((xi, y.T)),
                    delimiter=",",
                    header="xi,Q,P,U",
                    comments="",
                )
    write_rows(output / "refinement.csv", diagnostics)
    plots.equilibria(figures)
    plots.profiles(figures, solutions)
    print("Computing the two speed branches...", flush=True)
    ds = np.linspace(0.122, 0.134, 19)
    sp = np.array([waves.pair(value, EPS, REFINED) for value in ds])
    sing = np.array([waves.singular_speed(ds, front) for front in [True, False]]).T
    np.savetxt(
        output / "branches.csv",
        np.column_stack([ds, sp, sing]),
        delimiter=",",
        header="D,s_front,s_back,singular_front,singular_back",
        comments="",
    )
    plots.branches(figures, d, s, ds, sp, sing, reference["gap_at_D0"])
    print("Simulating the periodic patch...", flush=True)
    x, t, q, u = patch.simulate()
    plots.patch(figures, x, t, q, u)
    j = np.argmin(abs(x - patch.PROBE))
    i = np.argmin(abs(t - 34))
    for name, coord, Q, U, h in [
        ("probe", t, q[:, j], u[:, j], "t"),
        ("snapshot", x, q[i], u[i], "x"),
    ]:
        np.savetxt(
            output / f"{name}.csv",
            np.column_stack([coord, Q, U]),
            delimiter=",",
            header=h + ",q,u",
            comments="",
        )
    print(f"Saved tables, sampled waves and figures to {output}")
