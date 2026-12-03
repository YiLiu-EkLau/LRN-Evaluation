"""Regression checks for the public LRN contract, using only generated inputs."""
import unittest
from tempfile import TemporaryDirectory

import torch

from lrn_evaluation import (
    audit_checkpoint, intervene_maps, load_benchmark, map_movement,
    map_snapshot, node_score, run_matched_retraining, summarize_pairs,
)


class CheckpointTests(unittest.TestCase):
    def test_parameter_weighted_rms_and_independent_snapshot(self):
        model = torch.nn.Linear(3, 2)
        initial = map_snapshot(model.named_parameters())
        with torch.no_grad():
            model.weight.add_(2)
        final = map_snapshot(model.named_parameters())
        self.assertAlmostEqual(map_movement(initial, final), (6 * 4 / 8) ** 0.5, places=6)
        self.assertAlmostEqual(map_movement(initial, initial), 0.0)

    def test_paired_shuffle_and_mean(self):
        src = torch.tensor([1., 2., 4.])
        dst = src + 9
        order = torch.tensor([1, 2, 0])
        s, t = intervene_maps(src, dst, "shuffle", permutation=order)
        torch.testing.assert_close(s, src[order])
        torch.testing.assert_close(t - s, torch.full_like(s, 9))
        s, t = intervene_maps(src, dst, "mean")
        torch.testing.assert_close(s, src.mean().expand_as(src))
        self.assertTrue(torch.equal(src, torch.tensor([1., 2., 4.])))
        with self.assertRaises(ValueError):
            intervene_maps(src, dst, "shuffle", permutation=torch.tensor([0, 0, 1]))

    def test_drop_and_model_state(self):
        model = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(2, 2))
        model.train()
        model[1].eval()
        labels = torch.tensor([0, 1, 0])
        mask = torch.tensor([True, True, False])
        logits = torch.tensor([[2., 0.], [0., 2.], [0., 1.]])

        def predict(m, data, mode):
            self.assertFalse(any(child.training for child in m.modules()))
            return logits if mode == "native" else -logits

        report = audit_checkpoint(model, labels, predict=predict,
                                  score=lambda out, y: node_score(out, y, mask, "roc_auc"),
                                  modes=["reverse"])
        self.assertEqual(list(report["drop"]), [0., 1.])
        self.assertEqual([m.training for m in model.modules()], [True, True, False])

    def test_bad_split_is_rejected_before_fetch(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                load_benchmark("minesweeper", split=10, root=root)


class MatchedTests(unittest.TestCase):
    def test_validation_selection_and_balanced_split_weights(self):
        evaluated = []

        def fit(dataset, split, seed, family, config):
            def test():
                evaluated.append(config["lr"])
                return (0.8 if split == 0 else 0.5) if family == "full" else 0.4
            return config["lr"], test

        selected = run_matched_retraining(dataset="external", split_seeds=[(0, 1), (0, 2), (1, 1)],
                                         families=["full", "shared"], candidates=[{"lr": .1}, {"lr": .2}],
                                         fit_score=fit)
        self.assertEqual(evaluated, [.2] * 6)
        row = summarize_pairs(selected).iloc[0]
        self.assertEqual((row.n_pairs, row.n_splits), (3, 2))
        self.assertAlmostEqual(row.mean_difference, .25)
        self.assertAlmostEqual(row.ci_low, row.simultaneous_ci_low)
        with self.assertRaises(ValueError):
            summarize_pairs(selected.iloc[1:])


if __name__ == "__main__":
    unittest.main()
