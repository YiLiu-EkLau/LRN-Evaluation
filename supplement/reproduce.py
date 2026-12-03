"""Run the training and analysis suites with the settings used in the paper."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def run(module, *args):
    subprocess.run([sys.executable, "-m", "supplement." + module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("frames", "selected", "budget", "noise", "all"))
    parser.add_argument("--out", type=Path, default=Path("runs/supplement"))
    parser.add_argument("--upstream-root", default=os.environ.get("DNSD_ROOT"))
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "datasets/benchmarks"))
    parser.add_argument("--grid", type=Path, default=Path("results/raw/model_selection_grid.csv"),
                        help="Four-rate primary grid used in the budget comparison")
    args = parser.parse_args()
    if args.suite != "frames" and not args.upstream_root:
        parser.error("Set DNSD_ROOT or pass --upstream-root for graph experiments.")
    if args.suite in ("budget", "all") and not args.grid.is_file():
        parser.error(f"The budget comparison needs the primary validation grid at {args.grid}.")
    graph = ["--data-root", args.data_root, "--upstream-root", args.upstream_root]
    out = args.out
    if args.suite in ("frames", "all"):
        run("frames", "--suite", "initialization", "--etas", 0, "--out", out / "initialization")
        run("frames", "--suite", "nonlinear", "--out", out / "nonlinear")
        run("readout_width", "--out", out / "width")
    if args.suite in ("selected", "all"):
        run("graph_controls", "--stage", "selected", *graph, "--out", out / "graph")
    if args.suite in ("budget", "all"):
        run("graph_controls", "--stage", "optimization", *graph, "--grid", args.grid, "--out", out / "graph")
    if args.suite in ("frames", "selected", "budget", "all"):
        grid_args = ["--grid", args.grid] if args.suite in ("budget", "all") else []
        run("summarize_controls", "--root", out, *grid_args)
    if args.suite in ("noise", "all"):
        for branch in ("neighbor", "coboundary"):
            run("assignment_noise", "--mode", "run", "--branch", branch, *graph, "--out", out / "noise")
        run("compare_branches", "--root", out / "noise")


if __name__ == "__main__":
    main()
