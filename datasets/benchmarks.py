"""Fetch or verify the graph files used by the paper, using the standard library."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "lrn_evaluation" / "benchmarks.py"),
                   run_name="__main__")
