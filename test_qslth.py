"""Small, offline checks for the paper protocol and circuit implementation."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from qslth.__main__ import build_parser, plan
from qslth.data import amplitude_features_from_mnist, split_train_val
from qslth.export import (
    build_pruned_model_from_checkpoint,
    load_pruned_checkpoint,
    save_pruned_checkpoint,
    verify_pruned_equivalence,
)
from qslth.finetune import MaskedDenseAmplitude10QNN
from qslth.noise import repeated_depolarizing_probability, repeated_flip_probability
from qslth.qng import estimate_diagonal_qng_metric
from qslth.search import IterativeEdgePopupDenseAmplitude10QNN, build_parser as search_parser


class ProtocolTests(unittest.TestCase):
    def test_paper_budget_and_schedule(self):
        for eighths in range(1, 8):
            with self.subTest(eighths=eighths):
                args = build_parser().parse_args([
                    "pipeline", "--profile", "paper", "--keep", str(eighths / 8),
                ])
                _, steps = plan(args)
                search = search_parser().parse_args(steps[0][3:])
                self.assertEqual(search.auto_best_min_keep, 480 * eighths)
                self.assertEqual(search.add_per_iter, 3840 - 480 * eighths)
                self.assertEqual(search.post_target_score_batches, 98)
                self.assertEqual(search.post_target_iters, 15)
                self.assertEqual(search.selection_mode, "retopk")
                self.assertEqual(search.score_init_method, "uniform")
                self.assertEqual(search.auto_metric, "val_acc")
                self.assertEqual(steps[1][steps[1].index("--epochs") + 1], "5")
                self.assertEqual(steps[1][steps[1].index("--lr") + 1], "0.0015")

    def test_archived_settings_are_opt_in(self):
        args = build_parser().parse_args(["--profile", "checkpoint"])
        _, steps = plan(args)
        self.assertEqual(steps[1][steps[1].index("--lr") + 1], "0.0005")
        args.seed = 42
        _, steps = plan(args)
        self.assertEqual(steps[1][steps[1].index("--epochs") + 1], "15")
        args.keep = 0.25
        _, steps = plan(args)
        self.assertNotIn("--qng_preserve_grad_norm", steps[0])
        self.assertEqual(steps[1][steps[1].index("--epochs") + 1], "5")

    def test_normalization_and_reproducible_split(self):
        data = SimpleNamespace(
            data=torch.arange(32, dtype=torch.uint8).reshape(2, 4, 4),
            targets=torch.tensor([1, 2]),
        )
        x, y = amplitude_features_from_mnist(
            data, torch.arange(2), n_qubits=10, transform="sqrt",
            dtype=torch.float32, device=torch.device("cpu"), split_name="synthetic",
        )
        self.assertEqual(tuple(x.shape), (2, 1024))
        torch.testing.assert_close(x.norm(dim=1), torch.ones(2))
        self.assertEqual(x[:, 16:].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(y, data.targets))
        train, val = split_train_val(torch.arange(60), 1 / 6, seed=42)
        self.assertEqual((len(train), len(val)), (50, 10))
        self.assertFalse(set(train.tolist()) & set(val.tolist()))
        self.assertTrue(torch.equal(train, split_train_val(torch.arange(60), 1 / 6, seed=42)[0]))


class CircuitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(40)
        self.arch = dict(n_qubits=10, n_label_qubits=4, n_layers=1, entangler="CNOT",
                         simulator="default.qubit", diff_method="backprop",
                         readout_mode="qubit_marginal")
        self.model = IterativeEdgePopupDenseAmplitude10QNN(
            **self.arch, selection_mode="retopk", score_init_method="uniform",
        )
        self.model.set_active_from_top_scores(15)

    def test_exact_budget_even_with_ties_and_straight_through_gradients(self):
        with torch.no_grad():
            self.model.score_weights.zero_()
        self.assertEqual(self.model.hard_mask_stats(), (15, 30, 0.5))
        self.model.masked_weights().sum().backward()
        torch.testing.assert_close(self.model.score_weights.grad, self.model.fixed_weights)
        self.assertFalse(self.model.fixed_weights.requires_grad)

    def test_metric_on_zero_state(self):
        with torch.no_grad():
            self.model.fixed_weights.zero_()
        x = torch.zeros(1, 1024)
        x[0, 0] = 1
        metric = estimate_diagonal_qng_metric(self.model, x, max_samples=1)
        expected = torch.tensor([0.0, 0.25, 0.0]).expand_as(metric)
        torch.testing.assert_close(metric, expected)

    def test_finetuning_leaves_pruned_angles_zero(self):
        mask = self.model.hard_masks()[0]
        ft = MaskedDenseAmplitude10QNN(mask=mask, **self.arch)
        opt = torch.optim.AdamW(ft.parameters(), lr=0.001)
        x = torch.nn.functional.normalize(torch.rand(2, 1024), dim=1)
        before = ft.weights.detach().clone()
        logits, _ = ft(x)
        torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2])).backward()
        opt.step()
        ft.project_inactive_weights_()
        self.assertEqual(ft.weights[~mask].count_nonzero().item(), 0)
        self.assertFalse(torch.equal(before[mask], ft.weights[mask]))

    def test_export_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "search.pt", Path(tmp) / "pruned.pt"
            torch.save(dict(
                args=self.arch, dataset="FashionMNIST", model_state_dict=self.model.state_dict(),
                hard_mask=self.model.hard_masks()[0].flatten(),
            ), src)
            pruned, ckpt, meta = build_pruned_model_from_checkpoint(
                src, simulator=None, diff_method=None, dtype=None,
                torch_device=torch.device("cpu"), trainable_active_weights=False,
                allow_dense_full_mask=False,
            )
            self.assertEqual(meta["active_rotation_gates"], 15)
            self.assertEqual(meta["entangler_gates"], 10)
            check = verify_pruned_equivalence(
                pruned, self.model.masked_weights().detach(), {}, meta["arch"],
                samples=2, seed=1, dtype=torch.float32, torch_device=torch.device("cpu"),
            )
            self.assertLess(check["max_abs_output_diff"], 1e-5)
            self.assertLess(check["max_abs_label_prob_diff"], 1e-6)
            save_pruned_checkpoint(dst, pruned, ckpt, meta, check)
            loaded, payload = load_pruned_checkpoint(dst)
            self.assertEqual(payload["metadata"]["dataset"], "FashionMNIST")
            x = torch.nn.functional.normalize(torch.rand(2, 1024), dim=1)
            torch.testing.assert_close(loaded(x)[0], self.model(x)[0])

    def test_repeated_channels(self):
        for p in (0.0, 0.001, 0.6, 0.9, 1.0):
            self.assertAlmostEqual(repeated_flip_probability(p, 1), p)
            self.assertAlmostEqual(repeated_flip_probability(p, 2), 2 * p * (1 - p))
            self.assertAlmostEqual(repeated_depolarizing_probability(p, 1), p)


if __name__ == "__main__":
    unittest.main()
