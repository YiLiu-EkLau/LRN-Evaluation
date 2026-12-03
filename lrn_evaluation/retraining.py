"""Validation-selected retraining and paired comparisons for LRN-Evaluation."""
from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.stats import t


def _candidate_grid(families, candidates):
    if isinstance(candidates, Mapping):
        if set(candidates) != set(families):
            raise ValueError("The candidate grid must have one entry per requested family.")
        grid = {name: list(candidates[name]) for name in families}
    else:
        shared = list(candidates)
        grid = dict.fromkeys(families, shared)
    for name, configs in grid.items():
        if not configs or not all(isinstance(config, Mapping) for config in configs):
            raise ValueError(f"Supply a nonempty sequence of configuration dictionaries for {name!r}.")
    return grid


def _score(value, kind):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{kind} score must be finite; received {number!r}.")
    return number


def run_matched_retraining(*, dataset, split_seeds, families, candidates, fit_score,
                           maximize=True):
    """Select one retrained fit per family for each supplied (split, seed).

    dataset is a string label, split_seeds contains (split ID, integer seed)
    pairs, and families names the designs to compare. candidates accepts an
    ordered sequence of configuration dicts shared by all families or a dict
    mapping each family to its own sequence. Use [{}] for a single fixed fit.

    fit_score(dataset, split, seed, family, config) trains a fresh model and
    returns (validation_score, test_score). The second value may instead be a
    zero-argument function that evaluates the validation-selected checkpoint.
    Only the winner's test value is read. Ties select the first configuration
    supplied. Use maximize=False when lower validation values are better.

    Each callback receives the same split and seed across families and
    candidates. It sets its RNGs, implements the family's map rule, and uses
    the agreed split masks, initialization of shared parameters, budget and
    validation-based stopping rule. The returned DataFrame records the winning
    config and both scores, ready for summarize_pairs.
    """
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Supply a dataset name.")
    if isinstance(families, str):
        raise ValueError("Supply a sequence of family names.")
    families = list(families)
    if not families or any(not isinstance(name, str) or not name.strip() for name in families):
        raise ValueError("Supply at least one nonempty family name.")
    if len(families) != len(set(families)):
        raise ValueError("Family names must be unique.")
    pairs = [(split, operator.index(seed)) for split, seed in split_seeds]
    if not pairs or any(pd.isna(split) for split, _ in pairs):
        raise ValueError("Supply at least one (split, seed) pair with a nonmissing split ID.")
    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate (split, seed) pairs.")
    grid = _candidate_grid(families, candidates)
    records = []
    for split, seed in pairs:
        for family in families:
            best_val = -math.inf if maximize else math.inf
            for config in grid[family]:
                val, test = fit_score(dataset, split, seed, family, deepcopy(config))
                val = _score(val, "Validation")
                if (maximize and val > best_val) or (not maximize and val < best_val):
                    best_val = val
                    best_config = config
                    selected_test = test
            test_score = selected_test() if callable(selected_test) else selected_test
            records.append({
                "dataset": dataset, "split": split, "seed": seed, "family": family,
                "config": deepcopy(best_config), "val_score": best_val,
                "test_score": _score(test_score, "Test"),
            })
    return pd.DataFrame.from_records(records)


def summarize_pairs(records, *, baseline="full", confidence=0.95):
    """Compare validation-selected test scores with a baseline in each dataset.

    Accepts a DataFrame or rows with dataset, split, seed, family and
    test_score. Each family must have one fit per identical (split, seed)
    pair within a dataset. Supply separate datasets or calls for distinct
    metrics and training protocols.

    mean_difference is the signed baseline score minus the control score,
    in the metric's own units. Average paired seed differences within each
    split first, then give every split equal weight. ci_low and ci_high form
    an individual two-sided Student t interval over splits. simultaneous_ci_low
    and simultaneous_ci_high use Bonferroni bounds across the requested
    baseline-control comparisons within the dataset. With one split both
    intervals are NaN. n_pairs counts matched (split, seed) observations,
    and n_splits counts the units used in the interval.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1.")
    keys = ["dataset", "split", "seed", "family"]
    required = keys + ["test_score"]
    frame = pd.DataFrame(records)
    missing = [name for name in required if name not in frame]
    if missing:
        raise ValueError(f"Missing record columns: {', '.join(missing)}")
    frame = frame[required].copy()
    if frame.empty or frame.isna().any().any():
        raise ValueError("Paired records must contain at least one row and have complete keys and scores.")
    if frame.duplicated(keys).any():
        raise ValueError("Expected exactly one selected fit per dataset, split, seed and family.")
    frame["test_score"] = pd.to_numeric(frame["test_score"], errors="raise").astype(float)
    if not np.isfinite(frame["test_score"]).all():
        raise ValueError("All test scores must be finite.")

    summaries = []
    for dataset, group in frame.groupby("dataset", sort=False, observed=True):
        wide = group.pivot(index=["split", "seed"], columns="family", values="test_score")
        if baseline not in wide or len(wide.columns) < 2:
            raise ValueError(f"{dataset!r} requires a baseline {baseline!r} and at least one control.")
        if wide.isna().any().any():
            raise ValueError(f"Unmatched (split, seed) pairs across families in {dataset!r}.")
        splits = wide.groupby(level="split", sort=False, observed=True).mean()
        controls = wide.columns.drop(baseline)
        count = len(splits)
        critical = simultaneous_critical = math.nan
        if count > 1:
            alpha = 1 - confidence
            critical = t.isf(alpha / 2, count - 1)
            simultaneous_critical = t.isf(alpha / (2 * len(controls)), count - 1)
        for control in controls:
            differences = (wide[baseline] - wide[control]).groupby(
                level="split", sort=False, observed=True
            ).mean()
            mean = float(differences.mean())
            stderr = differences.std(ddof=1) / math.sqrt(count) if count > 1 else math.nan
            radius = critical * stderr
            simultaneous_radius = simultaneous_critical * stderr
            summaries.append({
                "dataset": dataset, "baseline": baseline, "control": control,
                "n_pairs": len(wide), "n_splits": count,
                "baseline_mean": float(splits[baseline].mean()),
                "control_mean": float(splits[control].mean()),
                "mean_difference": mean, "ci_low": mean - radius, "ci_high": mean + radius,
                "simultaneous_ci_low": mean - simultaneous_radius,
                "simultaneous_ci_high": mean + simultaneous_radius,
            })
    return pd.DataFrame.from_records(summaries)
