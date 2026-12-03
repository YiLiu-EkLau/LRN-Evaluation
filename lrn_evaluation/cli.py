"""Command-line summary of already selected, matched test scores."""
import argparse
import sys

import pandas as pd

from .retraining import summarize_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", help="CSV with dataset, split, seed, family and test_score")
    parser.add_argument("--baseline", default="full")
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    summary = summarize_pairs(pd.read_csv(args.scores), baseline=args.baseline,
                              confidence=args.confidence)
    summary.to_csv(sys.stdout, index=False)
