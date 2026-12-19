"""Offline checks for teacher target extraction, cache alignment and statistics."""
import argparse
import csv
import json
from itertools import permutations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from src import teacher_agreement as runner
from src.agreement_cache import dataset_metadata, _teacher_training_config, matching_files, read_features
from src.agreement_metrics import compare
from src.agreement_report import matrix
from src.dataset import TrainDataset, WorkerInvariantSampler
from src.teachers import TEACHERS


class MetricTests(unittest.TestCase):
    def test_expected_shuffled_jsd_matches_exhaustive_permutations(self):
        a = torch.tensor([[4., -1., 2., 0., 3.], [1., 5., 2., 4., 0.],
                          [-2., 0., 3., 1., 1.], [2., 5., 1., 1., 3.]], dtype=torch.double)
        b = a.flip(1)
        mask = torch.tensor([[1, 0, 1, 0, 0], [0, 0, 0, 1, 0],
                             [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        expected = []
        for p, q, keep in zip(a.softmax(1).numpy(), b.softmax(1).numpy(), mask.numpy()):
            negatives = np.flatnonzero(~keep)
            values = []
            for perm in permutations(negatives):
                shuffled = q.copy()
                shuffled[negatives] = q[list(perm)]
                values.append(jensenshannon(p, shuffled, base=2)**2)
            expected.append(np.mean(values))
        original, = compare({"a": a, "b": b}, "test", [1], "cpu")
        self.assertNotIn("jsd_shuffled_bits", original)
        for left, right in ((a, b), (b, a)):
            row, = compare({"a": left, "b": right}, "test", [1], "cpu",
                           rows_per_chunk=3, positive_mask=mask)
            self.assertAlmostEqual(row["jsd_bits"], original["jsd_bits"], places=12)
            self.assertAlmostEqual(row["jsd_shuffled_bits"], np.mean(expected), places=12)
            self.assertAlmostEqual(row["jsd_delta_bits"], np.mean(expected) - original["jsd_bits"], places=12)

    def test_shuffled_delta_can_be_negative_and_handles_underflow(self):
        a = torch.tensor([[0., 1000., -1000.]])
        b = torch.tensor([[0., -1000., 1000.]])
        row, = compare({"a": a, "b": b}, "test", [1], "cpu",
                       positive_mask=torch.tensor([[True, False, False]]))
        self.assertAlmostEqual(row["jsd_bits"], 1.)
        self.assertAlmostEqual(row["jsd_shuffled_bits"], .5)
        self.assertAlmostEqual(row["jsd_delta_bits"], -.5)

    def test_rank_ties_jsd_and_top_k_against_references(self):
        a = torch.tensor([[3., 3., 1., 0.], [2., 3., 0., 1.], [1., 1., 1., 1.]])
        b = torch.tensor([[2., 1., 0., 3.], [1., 0., 3., 2.], [0., 2., 3., 1.]])
        row, = compare({"a": a, "b": b}, "test", [1, 2], "cpu", rows_per_chunk=2)
        # scipy's jensenshannon returns the square root of divergence.
        js = [jensenshannon(p, q, base=2)**2 for p, q in zip(a.double().softmax(1), b.double().softmax(1))]
        self.assertAlmostEqual(row["jsd_bits"], np.mean(js), places=10)
        self.assertAlmostEqual(row["spearman"], np.mean([spearmanr(x, y)[0] for x, y in zip(a[:2], b[:2])]))
        self.assertEqual(row["spearman_valid_rows"], 2)
        self.assertEqual(row["spearman_undefined_rows"], 1)
        self.assertEqual(row["top_1"], 0)
        self.assertAlmostEqual(row["top_2"], 1 / 3)
        same, = compare({"a": a, "b": a}, "test", [1, 2], "cpu")
        self.assertAlmostEqual(same["jsd_bits"], 0)
        self.assertAlmostEqual(same["spearman"], 1)
        self.assertAlmostEqual(same["top_2"], 1)
        flat = torch.ones(3, 4)
        invalid, = compare({"a": flat, "b": b}, "test", [1], "cpu")
        self.assertIsNone(invalid["spearman"])
        extreme = torch.tensor([[1000., -1000.]])
        disjoint, = compare({"a": extreme, "b": -extreme}, "test", [1], "cpu")
        self.assertAlmostEqual(disjoint["jsd_bits"], 1)
        self.assertAlmostEqual(disjoint["spearman"], -1)

    def test_logits_match_original_kd_for_each_batch(self):
        args = runner.parse_args(["--root", "."])
        features = dict(sketch_features=torch.randn(6, 7).half(), photo_features=torch.randn(8, 7).half(),
                        sketch_text=torch.randn(5, 7), photo_text=torch.randn(5, 7))
        plan = torch.tensor([[[0, 1], [1, 1], [2, 3]], [[4, 7], [3, 2], [5, 4]]])
        scores = runner.kd_logits(args, features, plan, "cpu")
        for i, batch in enumerate(plan):
            sk = F.normalize(features["sketch_features"][batch[:, 0]].float())
            ph = F.normalize(features["photo_features"][batch[:, 1]].float())
            block = slice(3 * i, 3 * (i + 1))
            for key, reference in (
                ("sketch_photo", sk @ ph.T / .07),
                ("sketch_text", sk @ F.normalize(features["sketch_text"]).T / .02),
                ("photo_text", ph @ F.normalize(features["photo_text"]).T / .15),
            ):
                torch.testing.assert_close(scores[key][block], reference)
        self.assertEqual(scores["sketch_photo"].shape, (6, 3))
        self.assertEqual(scores["photo_text"].shape, (6, 5))


class CacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for category in ["cat", "dog", "owl", "bat"]:
            for mode in ("sketch", "photo"):
                folder = self.root / mode / category
                folder.mkdir(parents=True)
                for i in range(3):
                    Image.new("RGB", (8, 8), (i, 10, 20)).save(folder / f"{i}.png")
        self.flags = ["--root", str(self.root), "--batch_size", "4", "--top_k", "1", "2",
                      "--teacher_cache_dir", str(self.root), "--output_dir", str(self.root / "results"),
                      "--workers", "0", "--no_progress"]
        self.cfg = runner.parse_args(self.flags)
        self.data = TrainDataset(self.cfg)
        self.expected = {}
        for key in self.cfg.teachers:
            cfg = argparse.Namespace(**vars(self.cfg), teacher=key)
            self.expected[key] = {**dataset_metadata(cfg, self.data), **_teacher_training_config(cfg)}

    def payload(self, key):
        dim = TEACHERS[key].output_dim
        return dict(metadata=self.expected[key], teacher_best_epoch=1,
                    teacher_sketch_features=torch.randn(9, dim).half(),
                    teacher_photo_features=torch.randn(9, dim).half(),
                    teacher_sketch_text=torch.randn(3, dim),
                    teacher_photo_text=torch.randn(3, dim))

    def test_same_sampler_as_kd_and_drop_last(self):
        data = self.data
        self.assertEqual(data.all_categories, ["cat", "dog", "owl"])
        data.set_teacher_features(torch.arange(9), torch.arange(9))
        plan = runner.batch_plan(data, 4, 42)
        self.assertEqual(plan.shape, (2, 4, 2))
        for draw, pair in zip(WorkerInvariantSampler(data, 42), plan.view(-1, 2)):
            _, _, photo, sketch, _ = data[draw]
            self.assertEqual(pair.tolist(), [int(sketch), int(photo)])

    def test_positives_include_same_class_and_repeated_slots(self):
        plan = torch.tensor([[[0, 1], [3, 4], [2, 1], [1, 2]], [[6, 6], [3, 4], [7, 8], [4, 5]]])
        masks = runner.positive_masks(self.data, plan)
        self.assertEqual(masks["sketch_photo"].shape, (8, 4))
        self.assertEqual(masks["sketch_photo"][0].tolist(), [True, False, True, True])
        self.assertEqual(masks["sketch_photo"][4].tolist(), [True, False, True, False])
        for branch in ("sketch_text", "photo_text"):
            self.assertEqual(masks[branch].sum(1).tolist(), [1] * 8)
            self.assertEqual(masks[branch].long().argmax(1).tolist(), [0, 1, 0, 0, 2, 1, 2, 1])
        plan[0, 0, 1] = 4
        with self.assertRaisesRegex(ValueError, "labels disagree"):
            runner.positive_masks(self.data, plan)

    def test_incompatible_cache_is_skipped_and_bad_tensor_rejected(self):
        key = self.cfg.teachers[0]
        for field, value in (("pretrain_epochs", 5), ("sketch_fingerprint", "wrong"),
                             ("photo_fingerprint", "wrong"), ("classnames", ["owl", "cat", "dog"]),
                             ("teacher_pretrained", "other"), ("teacher_prompt_lr", .17)):
            payload = self.payload(key)
            payload["metadata"] = dict(payload["metadata"], **{field: value})
            torch.save(payload, self.root / "wrong.pt")
            self.assertFalse(matching_files(self.root, self.expected))
        with self.assertRaisesRegex(RuntimeError, "Missing matching caches"):
            runner.main(self.flags + ["--cache_only"])
        payload = self.payload(key)
        payload["teacher_photo_text"] = torch.randn(2, 3)
        torch.save(payload, self.root / "invalid.pt")
        with self.assertRaisesRegex(ValueError, "photo_text"):
            read_features(self.root / "invalid.pt", self.expected[key])

    def test_cache_only_end_to_end(self):
        for key in self.cfg.teachers:
            torch.save(self.payload(key), self.root / f"{key}.pt")
        with patch.object(runner, "train_features", side_effect=AssertionError("trained on cache hit")), \
                patch("torch.save", side_effect=AssertionError("saved checkpoint")), \
                patch("torch.cuda.is_available", return_value=False):
            runner.main(self.flags + ["--cache_only"])
        out, = (self.root / "results").iterdir()
        report = json.loads((out / "summary.json").read_text())
        self.assertTrue(report["complete"])
        self.assertNotIn("jsd_summary", report)
        self.assertEqual(report["plan"]["rows"], 8)
        with (out / "pairs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 30)
        self.assertEqual(len(list(out.glob("*.png"))), 4)
        self.assertFalse(list(out.glob("*.pt")))
        for branch in runner.BRANCHES:
            grid = matrix(self.cfg.teachers, report["comparisons"], branch, "spearman")
            np.testing.assert_allclose(grid, grid.T)
            self.assertEqual(np.isfinite(grid).sum(), 20)

    def test_shuffled_jsd_report(self):
        for key in self.cfg.teachers:
            torch.save(self.payload(key), self.root / f"{key}.pt")
        with patch("torch.cuda.is_available", return_value=False):
            runner.main(self.flags + ["--cache_only", "--shuffled_jsd"])
        out, = (self.root / "results").iterdir()
        report = json.loads((out / "summary.json").read_text())
        self.assertTrue(report["complete"])
        self.assertTrue((out / "heatmap_jsd_shuffled_bits.png").is_file())
        with (out / "pairs.csv").open() as f:
            pairs = list(csv.DictReader(f))
        with (out / "jsd_summary.csv").open() as f:
            means = list(csv.DictReader(f))
        self.assertEqual(len(pairs), 30)
        self.assertEqual(len(means), 3)
        for row, summary in zip(means, report["jsd_summary"]):
            self.assertEqual(int(row["pairs"]), 10)
            for key in ("jsd_bits", "jsd_shuffled_bits", "jsd_delta_bits"):
                values = [float(p[key]) for p in pairs if p["branch"] == row["branch"]]
                self.assertAlmostEqual(float(row[key]), np.mean(values))
                self.assertEqual(float(row[key]), summary[key])

    def test_missing_cache_trains_only_prompts_in_memory(self):
        import open_clip
        cfg = argparse.Namespace(**vars(self.cfg), teacher="openai_l14")
        cfg.max_size = 16
        cfg.teacher_prompt_depth = 2
        cfg.teacher_pretrain_batch_size = 4
        cfg.test_batch_size = 3
        model = open_clip.CLIP(
            embed_dim=32, vision_cfg=dict(image_size=16, width=64, layers=2, patch_size=8),
            text_cfg=dict(width=64, heads=1, layers=2),
        ).eval().requires_grad_(False)
        data = TrainDataset(cfg)
        with patch.object(runner, "load_backbone", return_value=model), \
                patch("torch.save", side_effect=AssertionError("saved teacher")):
            features, stats = runner.train_features(cfg, data, torch.device("cpu"))
        self.assertEqual(stats["epoch"], 1)
        self.assertEqual(stats["steps"], 2)
        self.assertEqual(features["sketch_features"].shape, (9, 32))
        self.assertEqual(features["photo_features"].shape, (9, 32))
        self.assertEqual(features["photo_text"].shape, (3, 32))
        self.assertEqual(features["sketch_text"].shape, (3, 32))
        self.assertFalse(list(self.root.rglob("*.pt")))


if __name__ == "__main__":
    unittest.main()
