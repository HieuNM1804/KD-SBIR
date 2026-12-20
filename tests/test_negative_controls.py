import unittest
from unittest.mock import patch

import torch

from src import negative_controls as runner
from src.losses import loss_fn
from controls_fixture import small_run


class NegativeControlsTests(unittest.TestCase):
    def test_targets(self):
        probs = torch.tensor([[.11, .03, .35, .20, .31], [.05, .15, .25, .23, .32],
                              [.45, .04, .01, .30, .20]], dtype=torch.double)
        mask = torch.tensor([[True, False, True, False, False], [True] * 5, [False] + [True] * 4])
        orig = probs.log()
        for mode in runner.MODES:
            output = runner.transform_targets(orig, mask, mode, torch.Generator().manual_seed(42))
            torch.testing.assert_close(output[mask], orig[mask])
            torch.testing.assert_close(output.exp().sum(1), torch.ones(3, dtype=torch.double))
            torch.testing.assert_close(output[1:], orig[1:])
            if mode == "uniform":
                torch.testing.assert_close(output.exp()[0, ~mask[0]], torch.full((3,), .18, dtype=torch.double))
            else:
                torch.testing.assert_close(output.sort(1).values, orig.sort(1).values)
        x = orig[:1].repeat(20, 1)
        y = mask[:1].repeat(20, 1)
        def shuffled():
            return runner.transform_targets(x, y, "shuffled", torch.Generator().manual_seed(123))
        torch.testing.assert_close(shuffled(), shuffled())
        self.assertGreater(shuffled().unique(dim=0).shape[0], 1)

    def test_three_masks_and_gradient_parity_for_unchanged_targets(self):
        args = runner.arguments(["--root", "."])
        labels = torch.tensor([2, 2, 1, 3])
        images = [torch.randn(4, width, requires_grad=True) for width in (7, 7, 9, 9)]
        text = [torch.randn(6, width) for width in (7, 7, 9, 9)]
        features = (*images, True, *text)
        original, _ = loss_fn(args, features)
        expected = torch.autograd.grad(original, images[:2])
        self.assertIsNone(runner.make_objective(args, {"mode": "original"}, "cpu"))
        for mode in ("uniform", "shuffled"):
            masks = []

            def identity(log_p, positive, *_):
                masks.append(positive)
                return log_p

            obj = runner.make_objective(args, {"mode": mode}, "cpu")
            with patch.object(runner, "transform_targets", side_effect=identity):
                cd, cm = obj(args, features, labels)
                total = args.lambda_domain * cd + args.lambda_modality * cm
                torch.testing.assert_close(total, original)
                torch.testing.assert_close(torch.autograd.grad(total, images[:2]), expected)
            self.assertEqual(len(masks), 3)
            torch.testing.assert_close(masks[0], labels[:, None] == labels[None, :])
            for mask in masks[1:]:
                torch.testing.assert_close(mask, torch.nn.functional.one_hot(labels, 6).bool())
            cd, cm = obj(args, features, labels)
            grads = torch.autograd.grad(cd + cm, images, allow_unused=True)
            self.assertTrue(all(g.isfinite().all() for g in grads[:2]))
            self.assertEqual(grads[2:], (None, None))

    def test_end_to_end(self):
        result = small_run(self, runner, [], 3)
        self.assertEqual(len(result["comparisons"]), 2)
        for pair, row in zip(result["comparisons"], result["summary"][1:]):
            self.assertEqual(pair["reference"], "original")
            self.assertAlmostEqual(pair["best_unseen_mAP_gain_pp"],
                                   100 * (result["summary"][0]["student_unseen_mAP"] - row["student_unseen_mAP"]))
