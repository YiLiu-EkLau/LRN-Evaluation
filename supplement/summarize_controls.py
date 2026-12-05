"""Summarize training runs, paired assignment tests and local nullity."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t


def ci(values):
    a = np.asarray(values, dtype=float)
    n = len(a)
    sd = float(a.std(ddof=1)) if n > 1 else None
    h = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
    return dict(
        n=n,
        mean=float(a.mean()),
        sd=sd,
        ci_low=float(a.mean() - h) if h is not None else None,
        ci_high=float(a.mean() + h) if h is not None else None,
    )


def write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--grid", type=Path, help="Four-rate primary grid for the Roman-Empire budget comparison")
    args = p.parse_args()
    root = Path(args.root)
    output = root / "summaries"
    output.mkdir(exist_ok=True)
    suites = {}
    for suite in ["graph", "initialization", "nonlinear"]:
        rows = [
            json.loads(p.read_text()) for p in (root / suite / "runs").glob("*.json")
        ]
        suites[suite] = [r for r in rows if r.get("status") == "ok"]
    graph = suites["graph"]
    selected = [r for r in graph if r["job"]["stage"] == "selected"]
    plan = root / "graph" / "selected_settings.json"
    selected_jobs = None
    if plan.is_file():
        jobs = json.loads(plan.read_text(encoding="utf-8"))["training_jobs"]
        selected_jobs = {job["job_id"] for job in jobs}
    seen = set()
    for result in selected:
        job = result["job"]
        if selected_jobs is not None and job["job_id"] not in selected_jobs:
            raise ValueError(f"Unexpected selected run {job['job_id']} for {plan}.")
        key = (job["dataset"], job["family"], job["split"])
        if key in seen:
            raise ValueError(f"Multiple selected runs for {key}; summarize one learning rate per split.")
        seen.add(key)
    per_split = []
    assignment = []
    maps = []
    for r in selected:
        j = r["job"]
        e = r["evaluation"]
        per_split.append(
            dict(
                dataset=j["dataset"],
                family=j["family"],
                metric=r["metric"],
                split=j["split"],
                lr=j["lr"],
                original_test=j.get("original_test"),
                rerun_test=r["training"]["test_score"],
                reproduction_difference=r.get("reproduction_test_difference"),
                training_assignment=e["training_assignment_score"],
                fresh_mean=e["fresh_draw_mean"],
                fresh_sd=e["fresh_draw_sd"],
                paired_drop=e["training_minus_fresh_mean"],
            )
        )
        for m in r.get("maps", []):
            maps.append(dict(dataset=j["dataset"], split=j["split"], **m))
    for key in sorted(set((r["dataset"], r["family"]) for r in per_split)):
        rows = [r for r in per_split if (r["dataset"], r["family"]) == key]
        for measure in ["training_assignment", "fresh_mean", "paired_drop"]:
            assignment.append(
                dict(
                    dataset=key[0],
                    family=key[1],
                    metric=rows[0]["metric"],
                    measure=measure,
                    complete=len(rows) == 10,
                    **ci([r[measure] for r in rows])
                )
            )
    write(output / "assignment_per_split.csv", per_split)
    write(output / "assignment_summary.csv", assignment)
    write(output / "map_diagnostics_per_layer.csv", maps)
    map_summary = []
    for dataset in sorted(set(r["dataset"] for r in maps)):
        for metric in [
            "normalized_dispersion",
            "effective_rank",
            "class_pair_variance_fraction",
            "feature_cosine_correlation",
            "degree_correlation",
        ]:
            # Layers are repeated measurements, not independent replicates.
            split_means = [
                np.mean(
                    [
                        r[metric]
                        for r in maps
                        if r["dataset"] == dataset and r["split"] == s
                    ]
                )
                for s in sorted(
                    set(r["split"] for r in maps if r["dataset"] == dataset)
                )
            ]
            map_summary.append(
                dict(
                    dataset=dataset,
                    measure=metric,
                    complete=len(split_means) == 10,
                    **ci(split_means)
                )
            )
    write(output / "map_diagnostics_summary.csv", map_summary)
    init_rows = []
    init_summary = []
    for r in suites["initialization"]:
        init_rows.append(
            dict(
                seed=r["seed"],
                eta=r["eta"],
                initialization=r["initialization"],
                native=r["native_score"],
                post_identity=r["post_identity_score"],
                retrained=r["retrained_identity_score"],
                reliance=r["reliance_identity"],
                replacement=r["replacement_identity"],
                initial_null=r["initial_energy_final_head"]["null_fraction"],
                final_null=r["final_energy_final_head"]["null_fraction"],
                update_null=r["update_energy_final_head"]["null_fraction"],
                update_norm=r["update_norm"],
            )
        )
    for key in sorted(set((r["eta"], r["initialization"]) for r in init_rows)):
        rows = [r for r in init_rows if (r["eta"], r["initialization"]) == key]
        for measure in [
            "native",
            "post_identity",
            "retrained",
            "reliance",
            "replacement",
            "initial_null",
            "final_null",
            "update_null",
            "update_norm",
        ]:
            vals = [r[measure] for r in rows if r[measure] is not None]
            if vals:
                init_summary.append(
                    dict(
                        eta=key[0],
                        initialization=key[1],
                        measure=measure,
                        complete=len(rows) == 20,
                        **ci(vals)
                    )
                )
    write(output / "initialization_per_seed.csv", init_rows)
    write(output / "initialization_summary.csv", init_summary)
    nonlinear = []
    for r in suites["nonlinear"]:
        linear_null = [
            q
            for q in r["perturbations"]
            if q["kind"] == "linear_null" and q["relative_scale"] == 0.1
        ]
        nonlinear.append(
            dict(
                seed=r["seed"],
                eta=r["eta"],
                component=r["component"],
                native=r["native_score"],
                local_nullity=r["local_nullity"],
                linear_null_logit_rms_at_10pct=float(
                    np.mean([q["logit_rms"] for q in linear_null])
                ),
                linear_null_flip_at_10pct=float(
                    np.mean([q["flip_rate"] for q in linear_null])
                ),
            )
        )
    write(output / "nonlinear_per_seed.csv", nonlinear)
    nonlinear_summary = []
    for key in sorted(set((r["eta"], r["component"]) for r in nonlinear)):
        rows = [r for r in nonlinear if (r["eta"], r["component"]) == key]
        for measure in [
            "native",
            "local_nullity",
            "linear_null_logit_rms_at_10pct",
            "linear_null_flip_at_10pct",
        ]:
            vals = [r[measure] for r in rows]
            nonlinear_summary.append(
                dict(
                    eta=key[0],
                    component=key[1],
                    measure=measure,
                    complete=len(rows) == 10,
                    minimum=min(vals),
                    maximum=max(vals),
                    **ci(vals)
                )
            )
    write(output / "nonlinear_summary.csv", nonlinear_summary)
    # New optimization candidates and historical original-grid candidates are
    # joined explicitly by validation rule; historical provenance is retained.
    grid = args.grid
    if grid is not None:
        with grid.open(newline="", encoding="utf-8-sig") as f:
            historical = list(csv.DictReader(f))
        candidates = []
        for r in historical:
            if (
                r["architecture"] == "dnsd"
                and r["dataset"] == "roman-empire"
                and r["model"] in ["full", "shuffled_full", "resampled_full"]
            ):
                candidates.append(
                    dict(
                        split=int(r["split"]),
                        family=r["model"],
                        lr=float(r["lr"]),
                        epochs=500,
                        val=float(r["val_score"]),
                        test=float(r["test_score"]),
                        source="primary_grid",
                    )
                )
        for r in graph:
            if r["job"]["stage"] == "optimization":
                j = r["job"]
                candidates.append(
                    dict(
                        split=j["split"],
                        family=j["family"],
                        lr=j["lr"],
                        epochs=j["epochs"],
                        val=r["training"]["val_score"],
                        test=r["training"]["test_score"],
                        source="expanded_grid",
                    )
                )
        write(output / "roman_optimization_candidates.csv", candidates)
        selection = []
        for budget in [500, 1000]:
            for family in ["full", "shuffled_full", "resampled_full"]:
                for split in range(10):
                    rs = [
                        r
                        for r in candidates
                        if r["split"] == split
                        and r["family"] == family
                        and r["epochs"] == budget
                    ]
                    if len(rs) == 6:
                        best = max(rs, key=lambda r: r["val"])
                        selection.append(dict(**best, complete_grid=True))
        write(output / "roman_optimization_selected.csv", selection)
        margins = []
        for budget in [500, 1000]:
            for control in ["shuffled_full", "resampled_full"]:
                diff = []
                for split in range(10):
                    rows = {
                        r["family"]: r
                        for r in selection
                        if r["split"] == split and r["epochs"] == budget
                    }
                    if "full" in rows and control in rows:
                        diff.append(rows["full"]["test"] - rows[control]["test"])
                if diff:
                    margins.append(
                        dict(
                            epochs=budget,
                            comparison="full-minus-" + control,
                            complete=len(diff) == 10,
                            **ci(diff)
                        )
                    )
        write(output / "roman_optimization_margins.csv", margins)
    status = {k: len(v) for k, v in suites.items()}
    for suite in suites:
        protocol = root / suite / "protocol.json"
        if protocol.is_file():
            status.setdefault("expected", {})[suite] = len(json.loads(protocol.read_text())["jobs"])
    (output / "completion.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
