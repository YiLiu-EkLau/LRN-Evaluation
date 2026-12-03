"""Paired difference between propagation branches for Appendix I, Table 19."""

import argparse
import csv
import json
import sys
from pathlib import Path
from scipy.stats import t
import numpy as np


def selected_scores(root, branch, protocol, endpoint):
    results = root / branch / "results"
    rows = json.loads((results / "summaries" / f"{protocol}_grid.json").read_text())[
        "rows"
    ]
    selected = json.loads(
        (results / "selections" / f"{protocol}_grid.json").read_text()
    )
    chosen = {
        (r["split"], r["family"]): float(r["lr"])
        for r in selected
        if r["endpoint"] == endpoint
    }
    values = {}
    for row in rows:
        key = row["split"], row["family"]
        if (
            row["endpoint"] == endpoint
            and key[1] in {"Full", "R8"}
            and row["lr"] == chosen[key]
        ):
            if key in values:
                raise ValueError(f"Repeated selection for {key}")
            values[key] = float(row["score"])
    return np.asarray([values[s, "Full"] - values[s, "R8"] for s in range(10)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(
        ["protocol", "branch_or_contrast", "n", "mean", "paired_95ci_half_width"]
    )
    for protocol, endpoint in (("fixed", "final"), ("bridge", "best")):
        a = selected_scores(args.root, "neighbor", protocol, endpoint)
        b = selected_scores(args.root, "coboundary", protocol, endpoint)
        for label, x in (
            ("neighbor", a),
            ("coboundary", b),
            ("neighbor_minus_coboundary", a - b),
        ):
            half = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            writer.writerow([protocol, label, len(x), x.mean(), half])


if __name__ == "__main__":
    main()
