import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.nn import functional as F

from clip.model import CLIP
from src import train
from src.losses import distill
from src.retrieval import retrieval_metrics


class SelfKDTests(unittest.TestCase):
    def test_shared_defaults(self):
        args = train.parse_args(["--root", "."])
        self.assertEqual((args.backbone, args.n_ctx_visual, args.prompt_depth), ("ViT-B/32", 3, 12))
        self.assertEqual((args.epochs, args.batch_size, args.seed), (5, 64, 42))
        self.assertEqual((args.lr, args.momentum, args.weight_decay), (0.1, 0.9, 1e-4))
        self.assertEqual((args.lambda_domain, args.lambda_modality), (2, 2))

    def test_symmetric_kd_on_three_distributions(self):
        args = train.parse_args(["--root", "."])
        ph, sk, tp, ts = [torch.randn(4, 12, requires_grad=True) for _ in range(4)]
        st, pt = torch.randn(7, 12), torch.randn(7, 12)
        # Deliberately invalid class IDs should have no effect on soft supervision.
        loss, parts = distill(args, (ph, sk, st, pt, torch.full((4,), 99)), tp, ts)

        def reference(a, b, c, d, temp):
            x = (F.cosine_similarity(a[:, None], b[None], dim=-1) / temp).log_softmax(1)
            y = (F.cosine_similarity(c[:, None], d[None], dim=-1) / temp).detach().log_softmax(1)
            return ((x.exp() - y.exp()) * (x - y)).sum(1).mean() / 2

        cd = reference(sk, ph, ts, tp, .07)
        cm = reference(sk, st, ts, st, .02) + reference(ph, pt, tp, pt, .15)
        torch.testing.assert_close(parts["domain_kd"], cd)
        torch.testing.assert_close(parts["modality_kd"], cm)
        torch.testing.assert_close(loss, 2 * cd + 2 * cm)
        expected = torch.autograd.grad(2 * cd + 2 * cm, (ph, sk))
        loss.backward()
        torch.testing.assert_close((ph.grad, sk.grad), expected)
        self.assertIsNone(tp.grad)
        self.assertIsNone(ts.grad)

    def test_full_gallery_cutoffs(self):
        q = torch.tensor([[1., 0.]])
        photos = torch.stack([torch.ones(250), torch.arange(250).float()], dim=1)
        labels = torch.zeros(250, dtype=torch.long)
        labels[[0, 100, 200]] = 1
        for split in ("sketchy_1", "sketchy_2", "tuberlin", "quickdraw"):
            result = retrieval_metrics(q, photos, torch.ones(1), labels, split, 1)
            short = split == "sketchy_2"
            expected = (1 + 2 / 101) / 2 if short else (1 + 2 / 101 + 3 / 201) / 3
            self.assertAlmostEqual(result["mAP"], expected, places=6)
            self.assertEqual(result["map_at"], 200 if short else "all")
            self.assertEqual(result["p_at"], 200 if split in ("sketchy_2", "quickdraw") else 100)
            self.assertAlmostEqual(result["precision"], .01)

    def test_both_stages_keep_best_seen_features_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, name in enumerate(("cat", "dog", "bat", "cow")):
                for mode, count in (("sketch", 2 + i % 2), ("photo", 4)):
                    folder = root / mode / name
                    folder.mkdir(parents=True)
                    for j in range(count):
                        Image.new("RGB", (16, 16), (j * 39, 60, 30 * i)).save(folder / f"{j}.png")
            args = train.parse_args(["--root", tmp, "--workers", "0", "--epochs", "2",
                                     "--batch_size", "4", "--test_batch_size", "3",
                                     "--output_dir", str(root / "out"), "--no_progress"])
            args.max_size = 16
            initial = []
            seen_banks = []
            original_evaluate = train.evaluate
            original_epoch = train.train_epoch

            def inspect_epoch(args, model, batches, optimizer, device, stage, epoch, targets):
                if epoch == 1:
                    initial.append(model.sketch_visual_prompt.ctx.detach().clone())
                    self.assertFalse(optimizer.state)
                if stage == "student":
                    self.assertIs(targets, seen_banks[0])
                stats = original_epoch(args, model, batches, optimizer, device, stage, epoch, targets)
                self.assertEqual(stats["steps"], 1)
                self.assertFalse(torch.equal(initial[-1], model.sketch_visual_prompt.ctx))
                return stats

            def simulate_peak(args, model, loaders, device, stage, epoch, split):
                scores, bank = original_evaluate(args, model, loaders, device, stage, epoch, split)
                if stage == "teacher":
                    if split == "seen":
                        seen_banks.append(bank)
                    else:
                        scores["precision"] = .8 if epoch == 1 else .7
                return scores, bank

            def tiny_clip(_):
                return CLIP(16, 16, 2, 64, 8, 77, 49408, 64, 1, 1)

            with patch.dict(train.UNSEEN_CLASSES, {"sketchy_2": ["bat", "cow"]}), \
                    patch.object(train, "train_epoch", side_effect=inspect_epoch), \
                    patch.object(train, "evaluate", side_effect=simulate_peak), \
                    patch.object(train, "_load_clip_model", side_effect=tiny_clip) as load, \
                    patch("torch.save", side_effect=AssertionError("No checkpoints")):
                report = train.run(args, torch.device("cpu"))
            self.assertEqual(load.call_count, 2)
            torch.testing.assert_close(initial[0], initial[1])
            self.assertEqual({p.name for p in report.directory.iterdir()}, {"metrics.csv", "metrics.json"})
            saved = json.loads((report.directory / "metrics.json").read_text())
            self.assertTrue(saved["complete"])
            self.assertEqual(saved["best_unseen"]["teacher"]["epoch"], 1)
            self.assertEqual(saved["classes"]["seen"], ["cat", "dog"])
            with (report.directory / "metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["stage"], r["epoch"], r["split"]) for r in rows],
                             [(s, e, v) for s in ("teacher", "student") for e in ("1", "2")
                              for v in ("seen", "unseen")])
            self.assertTrue(all((r["sketches"], r["photos"]) == ("5", "8") for r in rows))
