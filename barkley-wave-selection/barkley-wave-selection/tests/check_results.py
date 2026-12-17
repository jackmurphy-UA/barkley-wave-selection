"""Check an exported run against the small committed reference tables."""

import csv
import sys
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(output):
    # Absolute tolerances allow for different BLAS implementations and meshes.
    tolerances = {
        "order": 0.002,
        "scaled_error": 0.001,
        "max_rms_residual": 2e-8,
        "departure_distance": 1e-7,
        "arrival_distance": 1e-7,
    }
    for path in sorted(REFERENCE.glob("*.csv")):
        rows = read(output / path.name)
        expected = read(path)
        if len(rows) != len(expected) or not rows:
            raise ValueError(f"Unexpected row count in {path.name}")
        for i, (actual, target) in enumerate(zip(rows, expected), start=2):
            if actual.keys() != target.keys():
                raise ValueError(f"Unexpected columns in {path.name}")
            for key, value in target.items():
                label = f"{path.name} line {i}, {key}"
                if key in {"mesh", "edge", "state"} or value == "":
                    if actual[key] != value:
                        raise ValueError(label)
                elif key == "nodes_per_half":
                    # The adaptive mesh is platform dependent.
                    if int(actual[key]) < int(actual["initial_nodes"]):
                        raise ValueError(label)
                else:
                    np.testing.assert_allclose(
                        float(actual[key]),
                        float(value),
                        atol=tolerances.get(key, 5e-9),
                        rtol=5e-7,
                        err_msg=label,
                    )
        print(f"Verified {path.name}")
    for name in ("front", "back", "probe", "snapshot"):
        a = np.loadtxt(output / f"{name}.csv", delimiter=",", skiprows=1)
        if not np.isfinite(a).all() or not (np.diff(a[:, 0]) > 0).all():
            raise ValueError(f"Invalid samples in {name}")
        if name in {"front", "back"}:
            end = [0, 1.58188486] if name == "front" else [1.58188486, 0]
            np.testing.assert_allclose(a[[0, -1], 1], end, atol=1e-6)
    for filename in (
        "equilibria.pdf",
        "profiles.pdf",
        "branches.pdf",
        "patch.pdf",
        "branches.png",
    ):
        if (output / "figures" / filename).stat().st_size < 1024:
            raise ValueError(f"Invalid plot {filename}")
    print("Verified profile endpoints, sample grids and figure files.")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
