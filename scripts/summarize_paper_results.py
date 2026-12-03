"""Summarize the matched retraining, checkpoint, frame and transfer experiments."""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DATASETS = [
    "roman-empire", "amazon-ratings", "questions", "tolokers", "minesweeper"
]
FAMILIES = [
    "identity", "diagonal", "full", "capacity_full", "shuffled_full",
    "resampled_full", "layer_shared_full", "layer_shared_capacity",
]


def interval(values: pd.Series, alpha: float = 0.05) -> tuple[float, float, float, float]:
    values = values.astype(float).to_numpy()
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    radius = float(stats.t.ppf(1 - alpha / 2, len(values) - 1) * std / math.sqrt(len(values)))
    return mean, std, mean - radius, mean + radius


def sign_flip_p(values: pd.Series) -> float:
    values = values.astype(float).to_numpy()
    observed = abs(float(values.mean()))
    null = [
        abs(float(np.mean(values * np.asarray(signs))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    ]
    return float(np.mean(np.asarray(null) >= observed - 1e-15))


def holm(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=values.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, key in enumerate(ordered):
        running = max(running, (count - rank) * values[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def validate_grid(grid: pd.DataFrame) -> None:
    if len(grid) != 1680:
        raise ValueError(f"expected 1680 model-selection rows, found {len(grid)}")
    keys = ["dataset", "split", "seed", "architecture", "model", "lr"]
    if grid.duplicated(keys).any():
        raise ValueError("duplicate model-selection keys")
    if set(grid["status"]) != {"ok"}:
        raise ValueError("model-selection grid contains failed rows")


def selected_dnsd(grid: pd.DataFrame) -> pd.DataFrame:
    dnsd = grid[(grid.architecture == "dnsd") & grid.model.isin(FAMILIES)].copy()
    dnsd["val_score"] = dnsd.val_score.astype(float)
    chosen = dnsd.loc[
        dnsd.groupby(["dataset", "split", "seed", "model"])["val_score"].idxmax()
    ].copy()
    expected = len(DATASETS) * 10 * len(FAMILIES)
    if len(chosen) != expected:
        raise ValueError(f"expected {expected} selected DNSD rows, found {len(chosen)}")
    return chosen


def checkpoint_full(grid: pd.DataFrame) -> pd.DataFrame:
    full = grid[(grid.architecture == "dnsd") & (grid.model == "full")].copy()
    full["lr"] = full.lr.astype(float)
    full["val_score"] = full.val_score.astype(float)
    anchors = full[
        full.dataset.isin(["roman-empire", "minesweeper"])
        & np.isclose(full.lr, 0.01)
    ]
    selected_pool = full[~full.dataset.isin(["roman-empire", "minesweeper"])]
    selected = selected_pool.loc[
        selected_pool.groupby(["dataset", "split", "seed"])["val_score"].idxmax()
    ]
    output = pd.concat([anchors, selected], ignore_index=True)
    if len(output) != 50:
        raise ValueError(f"expected 50 checkpoint rows, found {len(output)}")
    return output


def summarize(root: Path, output: Path, include_directed: bool = True) -> None:
    output.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(root / "model_selection_grid.csv")
    validate_grid(grid)
    selected = selected_dnsd(grid)
    # Full and Resampled-F were rerun together for the selected-checkpoint
    # decomposition. These paired reruns are the values reported in the paper.
    rerun = pd.read_csv(root / "resampling_train.csv").rename(
        columns={"train_family": "model"}
    )
    if len(rerun) != 100 or set(rerun.status) != {"ok"}:
        raise ValueError("resampling training file must contain 100 successful rows")
    selected = pd.concat([
        selected[~selected.model.isin(["full", "resampled_full"])],
        rerun[["dataset", "split", "seed", "model", "test_score"]],
    ], ignore_index=True)

    absolute = (
        selected.groupby(["dataset", "model"], sort=False).test_score
        .agg(["mean", "std", "count"]).reset_index()
    )
    absolute.to_csv(output / "dnsd_absolute.csv", index=False)

    wide = selected.pivot(
        index=["dataset", "split", "seed"], columns="model", values="test_score"
    )
    comparisons = {
        "resampled_full": "full_minus_resampled",
        "layer_shared_full": "full_minus_shared",
        "layer_shared_capacity": "full_minus_shared_capacity",
    }
    comparisons.update({
        "identity": "full_minus_identity",
        "diagonal": "full_minus_diagonal",
        "capacity_full": "full_minus_capacity",
        "shuffled_full": "full_minus_fixed",
    })
    if wide.shape != (len(DATASETS) * 10, len(FAMILIES)) or wide.isna().any().any():
        raise ValueError("expected a full paired grid of eight scores on every split")
    rows = []
    raw_p = {}
    cached = {}
    for dataset in DATASETS:
        frame = wide.loc[dataset]
        for control, label in comparisons.items():
            diff = frame["full"] - frame[control]
            mean, std, low, high = interval(diff)
            _, _, simultaneous_low, simultaneous_high = interval(
                diff, alpha=0.05 / len(comparisons)
            )
            p = sign_flip_p(diff)
            rows.append({
                "dataset": dataset, "comparison": label, "mean": mean,
                "std": std, "ci95_low": low, "ci95_high": high,
                "simultaneous95_low": simultaneous_low,
                "simultaneous95_high": simultaneous_high,
                "sign_flip_p": p, "n": len(diff),
            })
            if control == "resampled_full":
                raw_p[dataset] = p
                cached[dataset] = len(rows) - 1
    adjusted = holm(raw_p)
    for dataset, index in cached.items():
        rows[index]["holm_p"] = adjusted[dataset]
    paired = pd.DataFrame(rows)
    paired.to_csv(output / "dnsd_paired.csv", index=False)
    # For min_j(Full - control_j), take the minimum of each set of endpoints.
    paired.groupby("dataset", sort=False).agg(
        full_minus_strongest_control=("mean", "min"),
        simultaneous95_low=("simultaneous95_low", "min"),
        simultaneous95_high=("simultaneous95_high", "min"),
    ).reset_index().to_csv(output / "dnsd_strongest_control.csv", index=False)
    grid[grid.architecture == "nsd"].groupby(
        ["dataset", "model", "lr"], sort=False
    ).test_score.agg(["mean", "std", "count"]).reset_index().to_csv(
        output / "nsd_anchor.csv", index=False
    )

    intervention = pd.read_csv(root / "selected_checkpoint_interventions.csv")
    if len(intervention) != 200:
        raise ValueError("selected checkpoint intervention file must contain 200 rows")
    checkpoint = checkpoint_full(grid)[
        ["dataset", "split", "seed", "parameter_move_rms"]
    ].copy()
    checkpoint["parameter_move_rms"] = checkpoint.parameter_move_rms.astype(float)
    mean_rows = intervention[intervention.intervention == "mean"].copy()
    identity = intervention[intervention.intervention == "identity"].groupby("dataset").score_drop.mean()
    shuffle = intervention[intervention.intervention == "shuffle"].groupby("dataset").score_drop.mean()
    movement = checkpoint.groupby("dataset").parameter_move_rms.mean()
    map_summary = mean_rows.groupby("dataset").agg(
        mean_score_drop=("score_drop", "mean"),
        flip_rate=("flip_rate", "mean"),
        logit_l2=("logit_l2", "mean"),
    )
    map_summary["parameter_move_rms_std"] = checkpoint.groupby("dataset").parameter_move_rms.std()
    intervention_sd = intervention.pivot_table(
        index="dataset", columns="intervention", values="score_drop", aggfunc="std"
    )
    for kind in ("identity", "shuffle", "mean"):
        map_summary[f"{kind}_score_drop_std"] = intervention_sd[kind]
    map_summary["parameter_move_rms"] = movement
    map_summary["identity_score_drop"] = identity
    map_summary["shuffle_score_drop"] = shuffle
    map_summary.reset_index().to_csv(output / "checkpoint_diagnostics.csv", index=False)

    label = pd.read_csv(root / "label_only_frame.csv")
    label = label[label.status == "ok"]
    if label.duplicated(["eta", "seed"]).any() or len(label) != 100 or set(label.status) != {"ok"}:
        raise ValueError("label-only file must contain 100 successful rows")
    label_columns = [
        "native_score", "post_identity_score", "post_shuffle_score", "post_mean_score",
        "retrained_identity_score",
        "reliance_identity", "replacement_identity", "null_energy_fraction",
        "effective_alignment", "map_movement",
    ]
    label_rows = []
    for eta, frame in label.groupby("eta"):
        for metric in label_columns:
            label_rows.append({
                "eta": eta, "metric": metric, "mean": frame[metric].mean(),
                "std": frame[metric].std(), "n": frame[metric].count(),
            })
    pd.DataFrame(label_rows).to_csv(output / "label_only_frame.csv", index=False)

    calibration = pd.read_csv(root / "correspondence_frame.csv")
    calibration = calibration[calibration.status == "ok"]
    if calibration.duplicated(["eta", "seed"]).any() or len(calibration) != 100 or set(calibration.status) != {"ok"}:
        raise ValueError("correspondence calibration must contain 100 successful rows")
    calibration.groupby("eta").agg(
        map_oracle_error_mean=("map_oracle_error", "mean"),
        map_oracle_error_std=("map_oracle_error", "std"),
        native_score_mean=("native_score", "mean"),
        post_identity_score_mean=("post_identity_score", "mean"),
        retrained_identity_score_mean=("retrained_identity_score", "mean"),
        n=("seed", "count"),
    ).reset_index().to_csv(output / "correspondence_frame.csv", index=False)

    evaluation = pd.read_csv(root / "resampling_evaluation.csv")
    if len(evaluation) != 700:
        raise ValueError("resampling evaluation must contain 700 rows")
    evaluation.groupby(
        ["dataset", "train_family", "eval_assignment", "aggregation", "k"]
    ).score.agg(["mean", "std", "count"]).reset_index().to_csv(
        output / "resampling_inference.csv", index=False
    )

    optimization = pd.read_csv(root / "optimization_seeds.csv")
    if len(optimization) != 36 or set(optimization.status) != {"ok"}:
        raise ValueError("expected 36 successful optimization-seed fits")
    opt_wide = optimization.pivot(
        index=["dataset", "split", "seed"], columns="train_family", values="test_score"
    )
    opt_rows = []
    for dataset in opt_wide.index.get_level_values("dataset").unique():
        frame = opt_wide.loc[dataset]
        diff = frame.full - frame.resampled_full
        mean, std, low, high = interval(diff)
        opt_rows.append({
            "dataset": dataset, "full_mean": frame.full.mean(),
            "resampled_mean": frame.resampled_full.mean(), "gap_mean": mean,
            "gap_std": std, "ci95_low": low, "ci95_high": high,
            "sign_flip_p": sign_flip_p(diff), "n": len(diff),
        })
    pd.DataFrame(opt_rows).to_csv(output / "optimization_seeds.csv", index=False)

    if include_directed:
        summarize_directed(root, output)

    print(absolute.pivot(index="dataset", columns="model", values="mean").round(4))
    print("\nPrimary paired comparisons")
    print(paired[paired.comparison == "full_minus_resampled"].round(5).to_string(index=False))
    print("\nCheckpoint diagnostics")
    print(map_summary.round(4).to_string())


def summarize_directed(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    directed = pd.read_csv(root / "directed_snn.csv")
    directed = directed[directed.status == "ok"]
    if len(directed) != 30 or directed.duplicated(["split", "seed", "mode"]).any():
        raise ValueError("expected 30 unique successful Texas fits")
    directed.groupby("mode").test_score.agg(["mean", "std", "count"]).reset_index().to_csv(
        output / "directed_snn_absolute.csv", index=False
    )
    directed_wide = directed.pivot(index=["split", "seed"], columns="mode", values="test_score")
    diff = directed_wide.native - directed_wide.resampled
    mean, std, low, high = interval(diff)
    pd.DataFrame([{
        "comparison": "native_minus_resampled", "mean": mean, "std": std,
        "ci95_low": low, "ci95_high": high, "sign_flip_p": sign_flip_p(diff),
        "n": len(diff),
    }]).to_csv(output / "directed_snn_paired.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/summaries"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--skip-directed", action="store_true", help="Summarize the primary workflow")
    group.add_argument("--directed-only", action="store_true", help="Summarize the Texas transfer")
    args = parser.parse_args()
    if args.directed_only:
        summarize_directed(args.raw_dir, args.out_dir)
    else:
        summarize(args.raw_dir, args.out_dir, include_directed=not args.skip_directed)


if __name__ == "__main__":
    main()
