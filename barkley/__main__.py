"""Run the study directly from the repository root."""

import argparse
from pathlib import Path

from . import model, study, waves


def main():
    parser = argparse.ArgumentParser(
        description="Barkley traveling waves at r=1.2 and zeta=0.79."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    speeds = commands.add_parser(
        "speeds", help="print the speed gap, crossing and formal prediction"
    )
    speeds.add_argument("--epsilon", type=float, default=model.EPS)
    speeds.add_argument(
        "--refined",
        action="store_true",
        help="extend the interval and tighten the residual tolerance",
    )
    commands.add_parser(
        "spectrum",
        help="print spatial eigenvalues at the singular reference parameters with positive recovery",
    )
    for name, desc in [
        ("shoot", "export exploratory trajectories at D0 and s0"),
        ("reproduce", "regenerate the tables, profiles and four report figures"),
    ]:
        sub = commands.add_parser(name, help=desc)
        sub.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.command == "spectrum":
        print(f"D={waves.D0:.11f}, s={waves.S0:.11f}, epsilon={model.EPS}")
        for name, state in model.STATES.items():
            print(name, state, model.spectrum(state, waves.S0, waves.D0, model.EPS))
    elif args.command == "speeds":
        if not 0 < args.epsilon < float("inf"):
            parser.error("Use a finite, positive epsilon.")
        study.print_speeds(
            study.speeds(args.epsilon, waves.REFINED if args.refined else waves.BASE)
        )
    elif args.command == "shoot":
        study.run_shooting(args.out)
    else:
        study.reproduce(args.out)


if __name__ == "__main__":
    main()
