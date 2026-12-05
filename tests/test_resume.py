"""Regression checks for reusing and summarizing experiment outputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit_utils.results import check_protocol
from supplement import frames, summarize_controls


class ResumeTests(unittest.TestCase):
    def test_frames_resume_preserves_training_budget(self):
        with TemporaryDirectory() as tmp:
            args = ["frames", "--out", tmp, "--suite", "initialization", "--epochs", "1",
                    "--seeds", "1", "--etas", "0", "--limit", "1"]
            with patch("sys.argv", args):
                frames.main()
            out = Path(tmp)
            result_path = next((out / "runs").glob("*.json"))
            result = result_path.read_bytes()
            protocol = (out / "protocol.json").read_bytes()
            with patch("sys.argv", args + ["--epochs", "1000"]):
                with self.assertRaisesRegex(ValueError, "epochs"):
                    frames.main()
            self.assertEqual(result, result_path.read_bytes())
            self.assertEqual(protocol, (out / "protocol.json").read_bytes())
            # Resume the same settings and finish the next queued job.
            with patch("sys.argv", args):
                frames.main()
            self.assertEqual(len(list((out / "runs").glob("*.json"))), 2)
            self.assertEqual(result, result_path.read_bytes())

    def test_legacy_results_require_verifiable_settings(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "train_raw.csv"
            output.write_text("old training records")
            path = Path(tmp) / "protocol.json"
            with self.assertRaisesRegex(ValueError, "no matching"):
                check_protocol(path, {"epochs": 10}, [output])
            self.assertFalse(path.exists())

    def test_summary_rejects_duplicate_selected_rates(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp) / "graph" / "runs"
            runs.mkdir(parents=True)
            for rate in [0.001, 0.01]:
                job = dict(dataset="questions", stage="selected", family="full", split=0, lr=rate)
                (runs / f"{rate}.json").write_text(json.dumps({"job": job, "status": "ok"}))
            with patch("sys.argv", ["summarize_controls", "--root", tmp]):
                with self.assertRaisesRegex(ValueError, "Multiple selected runs"):
                    summarize_controls.main()
