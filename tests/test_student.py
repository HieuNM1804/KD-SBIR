import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.nn import functional as F

from clip.model import CLIP
from src import train_student as app
from src.data_config import UNSEEN_CLASSES
from src.student import PromptStudent, paired_triplet, sample_negatives


def tiny_clip():
    return CLIP(16, 224, 2, 64, 112, 77, 49408, 64, 1, 1)


class StudentTests(unittest.TestCase):
    def test_negatives_and_paired_triplet(self):
        y = torch.tensor([0, 0, 1, 2])
        rng = torch.Generator().manual_seed(42)
        negatives = torch.stack([sample_negatives(y, rng) for _ in range(40)])
        self.assertTrue((y[negatives] != y).all())
        self.assertEqual(set(negatives[:, 0].tolist()), {2, 3})
        self.assertIsNone(sample_negatives(torch.zeros_like(y), rng))
        sk = torch.eye(4, requires_grad=True)
        ph = torch.eye(4)[[0, 2, 1, 3]].requires_grad_()
        neg = torch.tensor([2, 3, 0, 0])
        # Paired positives 1 and 2 are orthogonal, negative 3 and 0 are also orthogonal.
        loss = paired_triplet(sk, ph, neg, 0.3)
        self.assertAlmostEqual(loss.item(), 0.15, places=6)
        loss.backward()
        self.assertGreater(sk.grad.norm().item(), 0)
        self.assertGreater(ph.grad.norm().item(), 0)

    def test_frozen_backbone_and_actual_cross_entropies(self):
        torch.manual_seed(42)
        model = PromptStudent(tiny_clip(), ["a", "b_c", "d"], 3, 2, 42).train()
        self.assertFalse(model.backbone.training)
        self.assertEqual(model.sketch_text.shape, (3, 16))
        self.assertFalse(torch.equal(model.photo_text, model.sketch_text))
        sk, ph = torch.randn(2, 2, 3, 224, 224)
        y = torch.tensor([0, 1])
        neg = torch.tensor([1, 0])
        loss, terms = model(sk, ph, y, neg, 0.3, 2., 2.)
        scale = model.backbone.logit_scale.exp()
        for x, mode in ((sk, "sketch"), (ph, "photo")):
            logits = model.encode(x, mode) @ getattr(model, mode + "_text").T * scale
            torch.testing.assert_close(terms[mode + "_ce"], F.cross_entropy(logits, y))
        torch.testing.assert_close(loss, 2 * sum(terms.values()))
        loss.backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad
                            for p in model.backbone.parameters()))
        for p in model.prompts.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(), 0)

    def test_skip_before_forward(self):
        args = app.parse_args([])
        with self.assertRaisesRegex(RuntimeError, "No usable"):
            app.train_epoch(torch.nn.Identity(), [(None, None, None, None, torch.zeros(3))],
                            None, torch.Generator(), torch.device("cpu"), args)

    def test_two_epochs_separate_best_and_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("sketch", "photo"):
                for i, name in enumerate(("seen_a", "seen_b", "unseen")):
                    folder = root / mode / name
                    folder.mkdir(parents=True)
                    Image.new("RGB", (16, 16), ("red", "blue", "green")[i]).save(folder / "0.jpg")
            args = app.parse_args(["--root", tmp, "--output-dir", tmp, "--device", "cpu",
                                   "--epochs", "2", "--workers", "0", "--batch_size", "2",
                                   "--prompt_depth", "2"])
            def metrics(p):
                return dict(precision=p, mAP=1-p, map_k=200, p_k=200)
            with patch.dict(UNSEEN_CLASSES, {"sketchy_2": ["unseen"]}), \
                    patch.object(app, "load_backbone", return_value=tiny_clip()), \
                    patch.object(app, "evaluate", side_effect=[metrics(.8), metrics(.7)]):
                folder = app.run(args)
            report = json.loads((folder / "metrics.json").read_text())
            for tag, epoch in (("best", 1), ("last", 2)):
                data = torch.load(folder / (tag + ".ckpt"), weights_only=True)
                self.assertEqual(data["classes"], ["seen_a", "seen_b"])
                self.assertEqual(data["metrics"]["epoch"], epoch)
                self.assertEqual(data["metrics"], report[tag])
                self.assertEqual(len(data["prompts"]), 4)
                self.assertNotIn("backbone", data)

    def test_defaults(self):
        args = app.parse_args([])
        self.assertEqual((args.dataset, args.epochs, args.batch_size, args.n_ctx_visual,
                          args.prompt_depth, args.lr, args.momentum, args.weight_decay,
                          args.lambda_domain, args.lambda_modality, args.margin, args.seed),
                         ("sketchy_2", 5, 64, 3, 12, .11, .95, 1e-4, 2., 2., .3, 42))
