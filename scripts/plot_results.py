"""Render paper Figures 2–6 from the training and evaluation outputs (Matplotlib PDF)."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import t


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_frame_comparison(summary, out):
    eta = np.linspace(0, 1, 401)
    mean_direction = np.exp(2j * np.pi * eta[:, None] * np.arange(8) / 8).mean(axis=1)
    signal_to_noise = 2 * np.sqrt(8) / .75
    series = [
        ("Full", "native_score", np.full_like(eta, ndtr(signal_to_noise)),
         "#333333", "-", "o", 4.6),
        ("Identity, fixed", "post_identity_score", ndtr(signal_to_noise * mean_direction.real),
         "#955118", (0, (4, 2)), "s", 2.8),
        ("Identity, refit", "retrained_identity_score", ndtr(signal_to_noise * abs(mean_direction)),
         "#126472", (0, (1.2, 1.6)), "^", 3.0),
    ]
    observations = rows(summary / "label_only_frame.csv")
    fig, (oracle, fitted) = plt.subplots(1, 2, figsize=(3.3, 1.57), sharey=True)
    for label, metric, curve, color, linestyle, marker, size in series:
        oracle.plot(eta, curve, color=color, linestyle=linestyle, linewidth=1.25)
        values = sorted((r for r in observations if r["metric"] == metric),
                        key=lambda r: float(r["eta"]))
        fitted.plot([float(r["eta"]) for r in values], [float(r["mean"]) for r in values],
                    label=label, color=color, linestyle=linestyle, linewidth=1.25,
                    marker=marker, markersize=size, markeredgewidth=.7,
                    markerfacecolor="white" if metric == "native_score" else color)
    for axis, title in [(oracle, "Oracle alignment"), (fitted, "Fitted to labels")]:
        axis.set_title(title, fontsize=10, pad=1.7)
        axis.set_xlim(-.038, 1.038)
        axis.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
        axis.set_yticks([0, .5, 1], ["0", ".5", "1"])
        axis.set_ylim(-.025, 1.075)
        axis.tick_params(length=2.2, pad=1.6, labelsize=10)
        axis.grid(axis="y", color="#d6d6d6", linewidth=.5)
    oracle.set_ylabel("Accuracy", labelpad=1, fontsize=10)
    fig.text(.55, .158, "Frame spread η", ha="center", va="center", fontsize=10)
    fig.legend(*fitted.get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=10, handlelength=1.5, handletextpad=.3,
               columnspacing=.8, borderaxespad=.05, borderpad=.1)
    fig.subplots_adjust(left=.121, right=.983, bottom=.345, top=.855, wspace=.14)
    fig.savefig(out / "frame_comparison.pdf")
    plt.close(fig)

def plot_paired_comparison(summary, out):
    tasks = ["Roman-Empire", "Amazon-Ratings", "Questions", "Tolokers", "Minesweeper"]
    observations = {(r["dataset"], r["comparison"]): r for r in rows(summary / "dnsd_paired.csv")}
    controls = [
        ("full_minus_shared", "Shared-F", "o", "#88521e", "#88521e", 0.18),
        ("full_minus_resampled", "Resampled-F", "s", "#156270", "white", -0.18),
    ]
    fig, ax = plt.subplots(figsize=(3.3, 1.74))
    for metric, label, marker, color, face, offset in controls:
        summary = [observations[(task.lower(), metric)] for task in tasks]
        means = np.array([float(r["mean"]) for r in summary])
        lower = np.array([float(r["ci95_low"]) for r in summary])
        upper = np.array([float(r["ci95_high"]) for r in summary])
        ax.errorbar(
            means, np.arange(len(tasks), 0, -1) + offset,
            xerr=[means - lower, upper - means], fmt=marker, color=color,
            markerfacecolor=face, markeredgewidth=0.85, markersize=3.3,
            linewidth=1.05, capsize=1.8, label=label,
        )
    ax.set_yticks(range(1, 6), tasks[::-1])
    ax.set_ylim(0.54, 5.48)
    ax.set_xlim(-0.023, 0.075)
    ax.set_xticks([-.02, 0, .02, .04, .06], ["−.02", "0", ".02", ".04", ".06"])
    ax.axvline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.grid(axis="x", color="#dddddd", linewidth=0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2.5, pad=2)
    ax.set_xlabel("Paired difference (Full − control)", labelpad=1.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 1), borderaxespad=0, ncol=2,
               frameon=False, handlelength=1.25, handletextpad=0.35, columnspacing=1.15)
    fig.subplots_adjust(left=.312, right=.99, top=.855, bottom=.24)
    fig.savefig(out / "paired_comparison.pdf")
    plt.close(fig)


def plot_roles(raw, out):
    layers = rows(raw / "map_diagnostics.csv")
    strata = rows(raw / "roman_strata.csv")
    assert len(layers) == 80 and len(strata) == 40
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    })
    fig = plt.figure(figsize=(3.3, 1.27))
    left = fig.add_axes([.064, .31, .337, .51])
    right = fig.add_axes([.652, .31, .323, .51])
    fig.text(.01, .985, "(a) Variance fraction", va="top", fontweight="bold")
    fig.text(.492, .985, "(b) Accuracy drop", va="top", fontweight="bold")

    layer_ids = sorted({int(row["layer"]) for row in layers})
    fractions = [
        mean(float(row["class_pair_variance_fraction"]) for row in layers if int(row["layer"]) == k)
        for k in layer_ids
    ]
    left.bar(layer_ids, fractions, width=.70, color="#216879")
    left.set_ylim(0, 1)
    left.set_yticks([0, .5, 1], ["0", ".5", "1"])
    left.set_xticks(layer_ids, [str(k + 1) for k in layer_ids])
    left.set_xlim(-.58, len(layer_ids) - .42)
    left.set_xlabel("DNSD layer", labelpad=1)
    left.tick_params(length=2, pad=2)
    left.grid(axis="y", color="#d8d8d8", linewidth=.55)

    groups = [
        ("different_label", "Diff. classes", "#216879"),
        ("same_label", "Same class", "#216879"),
        ("high_feature_cosine", "High cosine", "#72614e"),
        ("low_feature_cosine", "Low cosine", "#72614e"),
    ]
    positions = [3.2, 2.2, 1, 0]
    for y, (group, label, color) in zip(positions, groups):
        drop = mean(float(row["score_drop"]) for row in strata if row["stratum"] == group)
        right.barh(y, drop, height=.57, color=color)
    right.set_ylim(-.5, 3.7)
    right.set_yticks(positions, [label for _, label, _ in groups])
    right.set_xlim(0, .3)
    right.set_xticks([0, .1, .2, .3], ["0", ".1", ".2", ".3"])
    right.tick_params(axis="x", length=2, pad=2)
    right.tick_params(axis="y", length=0, pad=2)
    right.grid(axis="x", color="#d8d8d8", linewidth=.55)
    fig.savefig(out / "class_pair_diagnostics.pdf")
    plt.close(fig)


COLORS = {
    "roman-empire": "#24704b",
    "amazon-ratings": "#a54535",
    "questions": "#59677a",
    "tolokers": "#b77a2b",
    "minesweeper": "#6f5b8c",
}
LABELS = {
    "roman-empire": "Roman-Empire",
    "amazon-ratings": "Amazon-Ratings",
    "questions": "Questions",
    "tolokers": "Tolokers",
    "minesweeper": "Minesweeper",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9.25,
            "axes.labelsize": 9.25,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def learning_rate_robustness(raw, out):
    grid = pd.read_csv(raw / "model_selection_grid.csv")
    data = grid[(grid["architecture"] == "dnsd") & grid["model"].isin(["full", "resampled_full"])]
    paired = data.pivot(
        index=["dataset", "split", "lr"],
        columns="model",
        values="test_score",
    ).reset_index()
    paired["gap"] = paired.full - paired.resampled_full

    fig, ax = plt.subplots(figsize=(7.0, 2.65))
    markers = ["o", "s", "^", "D", "v"]
    for marker, dataset in zip(markers, LABELS):
        frame = paired[paired.dataset == dataset].sort_values("lr")
        grouped = frame.groupby("lr").gap.agg(["mean", "std", "count"])
        half = t.ppf(0.975, grouped["count"] - 1) * grouped["std"] / np.sqrt(
            grouped["count"]
        )
        ax.errorbar(
            grouped.index,
            grouped["mean"],
            yerr=half,
            marker=marker,
            ms=4.0,
            capsize=2.2,
            linewidth=1.1,
            color=COLORS[dataset],
            label=LABELS[dataset],
        )

    ax.axhline(0, color="#6f6f6f", linewidth=0.7, linestyle=":")
    ax.set_xscale("log")
    ax.set_xticks([0.001, 0.003, 0.01, 0.03], labels=[".001", ".003", ".01", ".03"])
    ax.set_xlim(0.0008, 0.038)
    ax.set_ylim(-0.028, 0.082)
    ax.set_xlabel("common learning rate")
    ax.set_ylabel("Full − Resampled-F")
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        columnspacing=1.4,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.22, top=0.73)
    fig.savefig(out / "fig_s1_lr_robustness.pdf")
    plt.close(fig)


def layer_diagnostics(raw, out):
    data = pd.read_csv(raw / "map_diagnostics.csv")
    grouped = data.groupby("layer").agg(
        dispersion_mean=("normalized_dispersion", "mean"),
        dispersion_std=("normalized_dispersion", "std"),
        rank_mean=("effective_rank", "mean"),
        rank_std=("effective_rank", "std"),
        class_mean=("class_pair_variance_fraction", "mean"),
        class_std=("class_pair_variance_fraction", "std"),
        feature_mean=("feature_cosine_correlation", "mean"),
        feature_std=("feature_cosine_correlation", "std"),
        degree_mean=("degree_correlation", "mean"),
        degree_std=("degree_correlation", "std"),
    )
    layers = grouped.index.to_numpy() + 1

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.70))
    ax = axes[0]
    dispersion_line, = ax.plot(
        layers, grouped.dispersion_mean, "o-", color="#24704b", label="dispersion"
    )
    ax.fill_between(
        layers,
        grouped.dispersion_mean - grouped.dispersion_std,
        grouped.dispersion_mean + grouped.dispersion_std,
        color="#24704b",
        alpha=0.15,
        linewidth=0,
    )
    class_line, = ax.plot(
        layers,
        grouped.class_mean,
        "s-",
        color="#a54535",
        label="class-pair fraction",
    )
    ax.fill_between(
        layers,
        grouped.class_mean - grouped.class_std,
        grouped.class_mean + grouped.class_std,
        color="#a54535",
        alpha=0.12,
        linewidth=0,
    )
    ax.set(xlabel="layer", ylabel="normalized value", ylim=(0.4, 1.02))
    ax.set_title("(a) Edge variation", loc="left", fontweight="bold")
    fig.legend(
        [dispersion_line, class_line],
        ["dispersion", "class-pair fraction"],
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.075, 0.985),
        columnspacing=1.0,
        handlelength=1.5,
        handletextpad=0.5,
    )

    ax = axes[1]
    ax.plot(layers, grouped.rank_mean, "o-", color="#59677a")
    ax.fill_between(
        layers,
        grouped.rank_mean - grouped.rank_std,
        grouped.rank_mean + grouped.rank_std,
        color="#59677a",
        alpha=0.16,
        linewidth=0,
    )
    ax.set(xlabel="layer", ylabel="effective rank", ylim=(0, 34))
    ax.set_title("(b) Action rank", loc="left", fontweight="bold")

    ax = axes[2]
    ax.axhline(0, color="#6f6f6f", linewidth=0.7, linestyle=":")
    feature_line, = ax.plot(
        layers, grouped.feature_mean, "o-", color="#6f5b8c", label="feature cosine"
    )
    degree_line, = ax.plot(
        layers, grouped.degree_mean, "s-", color="#b77a2b", label="endpoint degree"
    )
    ax.set(xlabel="layer", ylabel="Pearson correlation", ylim=(-0.15, 0.23))
    ax.set_title("(c) Edge covariates", loc="left", fontweight="bold")
    fig.legend(
        [feature_line, degree_line],
        ["feature cosine", "endpoint degree"],
        frameon=False,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.985),
        columnspacing=1.0,
        handlelength=1.5,
        handletextpad=0.5,
    )

    for ax in axes:
        ax.set_xticks([1, 2, 4, 6, 8])
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.20, top=0.78, wspace=0.42)
    fig.savefig(out / "fig_s2_layer_diagnostics.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10, "pdf.fonttype": 42, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
    }):
        plot_frame_comparison(args.summary_dir, args.out_dir)
        plot_paired_comparison(args.summary_dir, args.out_dir)
        plot_roles(args.raw_dir, args.out_dir)
    with mpl.rc_context():
        configure_matplotlib()
        learning_rate_robustness(args.raw_dir, args.out_dir)
        layer_diagnostics(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
