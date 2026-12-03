"""Collate fresh learning-rate runs into the canonical paper audit files."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DNSD_MODELS = [
    "identity", "diagonal", "full", "capacity_full", "shuffled_full",
    "resampled_full", "layer_shared_full", "layer_shared_capacity",
]
NSD_MODELS = ["identity", "diagonal", "full", "capacity_full"]
DATASETS = [
    "roman-empire", "amazon-ratings", "questions", "tolokers", "minesweeper"
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-root", type=Path, default=Path("results/grid"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/raw"))
    args = parser.parse_args()

    # Preserve the reported first-maximum tie rule and candidate order.
    dnsd_dirs = [args.grid_root / f"dnsd_lr_{tag}" for tag in ("0p01", "0p001", "0p003", "0p03")]
    train = pd.concat(
        [pd.read_csv(path / "train_raw.csv") for path in dnsd_dirs]
        + [pd.read_csv(args.grid_root / "nsd_anchor" / "train_raw.csv")],
        ignore_index=True,
    )
    keep = (
        ((train.architecture == "dnsd") & train.model.isin(DNSD_MODELS))
        | ((train.architecture == "nsd") & train.model.isin(NSD_MODELS))
    )
    train = train[keep & (train.status == "ok")].copy()
    keys = ["dataset", "split", "seed", "architecture", "model", "lr"]
    if len(train) != 1680 or train.duplicated(keys).any():
        raise ValueError("the completed grid must contain 1680 unique successful rows")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.out_dir / "model_selection_grid.csv", index=False)

    intervention = pd.concat(
        [pd.read_csv(path / "intervention_raw.csv") for path in dnsd_dirs],
        ignore_index=True,
    )
    intervention = intervention[
        (intervention.architecture == "dnsd")
        & (intervention.model == "full")
        & (intervention.status == "ok")
    ].copy()
    full = train[(train.architecture == "dnsd") & (train.model == "full")].copy()
    full["lr"] = full.lr.astype(float)
    full["val_score"] = full.val_score.astype(float)
    chosen = []
    for dataset in DATASETS:
        for split in range(10):
            cells = full[(full.dataset == dataset) & (full.split == split)]
            if dataset in {"roman-empire", "minesweeper"}:
                row = cells.loc[(cells.lr - 0.01).abs().idxmin()]
            else:
                row = cells.loc[cells.val_score.idxmax()]
            chosen.append((dataset, split, float(row.lr)))
    selected = pd.concat([
        intervention[
            (intervention.dataset == dataset)
            & (intervention.split == split)
            & (intervention.lr.astype(float) == lr)
        ]
        for dataset, split, lr in chosen
    ], ignore_index=True)
    if len(selected) != 200 or selected.duplicated(["dataset", "split", "seed", "intervention"]).any():
        raise ValueError(f"expected 200 selected intervention rows, found {len(selected)}")
    selected.to_csv(args.out_dir / "selected_checkpoint_interventions.csv", index=False)
    print("wrote 1680 model-selection rows and 200 selected interventions")


if __name__ == "__main__":
    main()
