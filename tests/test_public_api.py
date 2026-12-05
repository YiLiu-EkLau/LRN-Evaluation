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

    def test_auc_ranks_single_and_two_logits_consistently(self):
        labels = torch.tensor([0, 1])
        mask = torch.tensor([True, True])
        for margins in ([20., 21.], [-121., -120.], [900., 901.], [7., 7.]):
            with self.subTest(margins=margins):
                z = torch.tensor(margins, dtype=torch.float32)
                offset = torch.tensor([50., -50.])
                two_logits = torch.stack([offset, offset + z], dim=1)
                expected = 0.5 if margins[0] == margins[1] else 1.0
                for logits in (z, two_logits):
                    self.assertEqual(node_score(logits, labels, mask, "roc_auc"), expected)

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


class TransportTests(unittest.TestCase):
    def test_matrix_applies_sender_map_then_receiver_adjoint(self):
        from experiments.run_upstream_dnsd_audit import edge_transport_matrix

        receiver = torch.tensor([[1., 2.], [0., 1.]])
        sender = torch.tensor([[2., 0.], [1., 3.]])
        features = torch.tensor([2., -1.])
        edge_features = sender @ features
        received = receiver.T @ edge_features
        torch.testing.assert_close(received, torch.tensor([4., 7.]))

        action = edge_transport_matrix(receiver.unsqueeze(0), sender.unsqueeze(0))[0]
        torch.testing.assert_close(action @ features, received)


class EnsembleTests(unittest.TestCase):
    def test_probability_ensemble_preserves_averaging_and_tail_ranks(self):
        from types import SimpleNamespace
        from experiments.run_resampling_decomposition import stochastic_evaluation

        class Draws(torch.nn.Module):
            def __init__(self, margins):
                super().__init__()
                self.margins = iter(margins)

            def forward(self, x, edge_index, map_mode):
                margin = torch.tensor(next(self.margins))
                return torch.stack([torch.zeros_like(margin), margin], dim=1)

        graph = SimpleNamespace(x=None, edge_index=None, y=torch.tensor([0, 1]),
                                test_mask=torch.tensor([True, True]))
        # Mean probabilities rank class 1 higher; mean logits reverse that order.
        for margins in ([[20., 1.], [0., 1.], [0., 1.]], [[900., 901.]] * 3):
            with self.subTest(margins=margins):
                rows = stochastic_evaluation(Draws(margins), graph, "roc_auc", "resample", 3, [3])
                self.assertEqual(rows[1][:3], ("probability_ensemble", 3, 1.0))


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
