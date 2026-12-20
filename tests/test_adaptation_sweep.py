import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import open_clip
from PIL import Image
import torch

from clip.model import CLIP
from src import adaptation_sweep as sweep
from src.sweep_report import SweepReport


class SweepTests(unittest.TestCase):
    def test_default_protocol(self):
        args = sweep.sweep_args(["--root", "."])
        self.assertEqual((args.teacher, args.backbone), ("dfn5b_h14", "ViT-B/32"))
        self.assertEqual((args.epochs, args.lr, args.momentum), (5, .11, .95))
        self.assertEqual((args.teacher_n_ctx_visual, args.n_ctx_visual), (9, 3))
        self.assertEqual((args.teacher_pretrain_batch_size, args.batch_size), (64, 64))
        plan = sweep.make_plan(args.points, 57587 // 64)
        self.assertEqual([r["step"] for r in plan.values()], [0, 0, 90, 225, 450, 674, 899])
        self.assertEqual([r["percent"] for r in plan.values()], [None, 0, 10, 25, 50, 75, 100])

    def test_same_epoch_used_for_both_splits_ties_and_last(self):
        with tempfile.TemporaryDirectory() as root:
            args = sweep.sweep_args(["--root", root, "--output_dir", root, "--epochs", "3"])
            report = SweepReport(args, sweep.make_plan(["100"], 899),
                                 SimpleNamespace(classes={}, counts={}), torch.device("cpu"))
            for epoch, precision in enumerate([.99, .8, .8, .7]):
                scores = dict(map_at=200, p_at=200, mAP=epoch / 10, precision=precision)
                report.record("100", epoch, {"seen": dict(scores, mAP=epoch / 5), "unseen": scores})
            summary, = report.summary
            self.assertEqual(summary["best_epoch"], 1)
            self.assertEqual(summary["student_seen_mAP"], .2)
            self.assertEqual(summary["student_unseen_mAP"], .1)
            self.assertEqual(summary["last_unseen_mAP"], .3)
            with ZipFile(report.archive) as z:
                self.assertFalse(json.loads(z.read("results.json"))["complete"])

    def test_seven_students_from_one_continuous_teacher(self):
        with tempfile.TemporaryDirectory() as root:
            for i, cls in enumerate(("cat", "dog", "bat", "cow")):
                for mode in ("sketch", "photo"):
                    folder = Path(root) / mode / cls
                    folder.mkdir(parents=True)
                    count = (11 if mode == "sketch" else 12) if i < 2 else 2
                    for j in range(count):
                        Image.new("RGB", (16, 16), (i * 50, j * 15, 80)).save(folder / f"{j}.png")
            args = sweep.sweep_args(["--root", root, "--output_dir", str(Path(root) / "out"),
                                     "--workers", "0", "--epochs", "2", "--batch_size", "8",
                                     "--test_batch_size", "7", "--teacher_pretrain_batch_size", "2",
                                     "--teacher_prompt_depth", "2", "--no_progress"])
            args.max_size = 16
            teacher = open_clip.CLIP(
                embed_dim=32, vision_cfg=dict(image_size=16, width=64, layers=2, patch_size=8),
                text_cfg=dict(width=64, heads=1, layers=2),
            ).eval().requires_grad_(False)
            teacher.text_tokenizer = open_clip.get_tokenizer("ViT-B-32")
            banks = {}
            original = sweep.fit_student

            def fit(cfg, point, data, *rest):
                self.assertEqual(data.teacher_photo_features.shape, (24, 32))
                self.assertEqual(data.teacher_sketch_features.shape, (22, 32))
                banks[point] = data.teacher_sketch_features.clone()
                original(cfg, point, data, *rest)

            def tiny_clip(_):
                return CLIP(16, 16, 2, 64, 8, 77, 49408, 64, 1, 1)

            with patch.dict(sweep.UNSEEN_CLASSES, {"sketchy_2": ["bat", "cow"]}), \
                    patch.object(sweep, "_load_teacher", return_value=teacher), \
                    patch.object(sweep, "_load_clip_model", side_effect=tiny_clip) as load, \
                    patch.object(sweep, "fit_student", side_effect=fit), \
                    patch.object(sweep, "train_teacher_prompts", wraps=sweep.train_teacher_prompts) as train, \
                    patch("torch.save", side_effect=AssertionError("No checkpoints")):
                report = sweep.run(args, torch.device("cpu"))
            self.assertEqual(train.call_count, 1)
            self.assertEqual(load.call_count, 7)
            self.assertFalse(torch.equal(banks["pretrained"], banks["init"]))
            self.assertFalse(torch.equal(banks["init"], banks["100"]))
            self.assertEqual(report.plan["100"]["sgd_updates"], report.training["total_steps"])
            with ZipFile(report.archive) as z:
                self.assertEqual(set(z.namelist()), {"history.csv", "summary.csv", "results.json", "sweep.png"})
                self.assertEqual(len(list(csv.DictReader(z.read("summary.csv").decode().splitlines()))), 7)
                result = json.loads(z.read("results.json"))
                self.assertTrue(result["complete"])
                self.assertEqual(len(result["history"]), 21)
                self.assertEqual(result["counts"]["unseen"]["photos"], 4)
                self.assertEqual(result["counts"]["seen"]["sketches"], 22)
                self.assertEqual(result["history"][-1]["steps"], 2)
