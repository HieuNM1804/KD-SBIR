"""Small offline checks for full seen retrieval and distillation."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torchmetrics.functional.retrieval import retrieval_average_precision, retrieval_precision

from src.teacher_retrieval import SeenReport, retrieval_metrics
from src.train import get_loaders, parse_args


class SeenMetricsTests(unittest.TestCase):
    def test_small_teacher_then_student(self):
        import open_clip
        from pytorch_lightning import Trainer
        from clip.model import CLIP
        from src.model import ZS_SBIR

        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("photo", "sketch"):
                for category, color in [("cat", "red"), ("dog", "blue")]:
                    folder = Path(tmp) / mode / category
                    folder.mkdir(parents=True)
                    for i in range(2):
                        Image.new("RGB", (16, 16), color).save(folder / f"{i}.png")
            args = parse_args(["--root", tmp, "--output_dir", tmp, "--workers", "0",
                               "--teacher_pretrain_epochs", "2", "--teacher", "openai_b32",
                               "--teacher_pretrain_batch_size", "4", "--batch_size", "4",
                               "--teacher_prompt_depth", "2", "--test_batch_size", "3",
                               "--max_size", "16", "--epochs", "1", "--no_progress"])
            train, sk, ph = get_loaders(args)
            data = train.dataset
            report = SeenReport(args, data)
            student = CLIP(32, 16, 2, 64, 8, 77, 49408, 64, 1, 2)
            teacher = open_clip.CLIP(
                embed_dim=32, vision_cfg=dict(image_size=16, width=64, layers=2, patch_size=8),
                text_cfg=dict(width=64, heads=1, layers=2),
            ).eval().requires_grad_(False)
            teacher.text_tokenizer = open_clip.get_tokenizer("ViT-B-32")
            with patch("src.model._load_clip_model", return_value=student), \
                    patch("src.model._load_teacher", return_value=teacher):
                model = ZS_SBIR(args, data.all_categories, report)
            model.prepare_teacher(data)
            stats = report.teacher_training
            self.assertEqual([entry["epoch"] for entry in stats["history"]], [1, 2])
            self.assertEqual(stats["total_steps"], 2)
            self.assertEqual([(r["teacher"], r["epoch"]) for r in report.rows], [("openai_b32", 2)])
            self.assertIsNone(model.model._teacher)
            self.assertIsNone(model.model.teacher_prompts)
            initial = model.model.sketch_visual_prompt.ctx.detach().clone()
            trainer = Trainer(accelerator="cpu", devices=1, max_epochs=1, num_sanity_val_steps=0,
                              enable_checkpointing=False, logger=False, enable_progress_bar=False,
                              enable_model_summary=False)
            trainer.fit(model, train, [sk, ph])
            self.assertFalse(torch.equal(initial, model.model.sketch_visual_prompt.ctx))
            self.assertEqual([(r["stage"], r["epoch"]) for r in report.rows],
                             [("teacher", 2), ("student", 1)])
            with (report.directory / "metrics.csv").open() as stream:
                self.assertEqual([r["epoch"] for r in csv.DictReader(stream)], ["2", "1"])
            saved = json.loads((report.directory / "metrics.json").read_text())
            self.assertTrue(saved["complete"])
            self.assertEqual(saved["teacher_training"]["epoch"], 2)

    def test_cutoffs_match_torchmetrics_across_chunks(self):
        rng = torch.Generator().manual_seed(53)
        sketches = torch.randn(9, 32, generator=rng)
        photos = torch.randn(259, 32, generator=rng)
        qlabels = torch.arange(9) % 4
        plabels = torch.arange(len(photos)) % 3
        for dataset, ap_k, p_k in [("sketchy_1", None, 100), ("sketchy_2", 200, 200),
                                  ("tuberlin", None, 100), ("quickdraw", None, 200)]:
            refs = []
            for q, label in zip(sketches, qlabels):
                score = (torch.cosine_similarity(q[None], photos) + 1) / 2
                same = plabels == label
                refs.append((retrieval_average_precision(score, same, top_k=ap_k),
                             retrieval_precision(score, same, top_k=p_k)))
            ap, precision = torch.tensor(refs).mean(0)
            scores = retrieval_metrics(sketches, photos, qlabels, plabels, dataset, 4)
            self.assertEqual(scores["map_at"], ap_k or "all")
            self.assertEqual(scores["p_at"], p_k)
            self.assertAlmostEqual(scores["mAP"], ap.item(), places=6)
            self.assertAlmostEqual(scores["precision"], precision.item(), places=6)

    def test_training_drops_last_but_validation_includes_every_seen_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for category, n_sketch, n_photo in [("cat", 2, 4), ("dog", 3, 5), ("bat", 1, 2)]:
                for mode, count in [("sketch", n_sketch), ("photo", n_photo)]:
                    folder = root / mode / category
                    (folder / "_contact_sheets").mkdir(parents=True)
                    for i in range(count):
                        Image.new("RGB", (4, 4)).save(folder / f"{i}.png")
            args = parse_args(["--root", tmp, "--output_dir", tmp, "--workers", "0",
                               "--teacher_pretrain_batch_size", "4", "--batch_size", "4",
                               "--test_batch_size", "2", "--epochs", "2", "--no_progress"])
            train, sk, ph = get_loaders(args)
            data = train.dataset
            self.assertEqual(data.all_categories, ["cat", "dog"])
            self.assertEqual(len(train), 1)
            self.assertEqual([len(x) for x in sk], [2, 2, 1])
            self.assertEqual([len(x) for x in ph], [2, 2, 2, 2, 1])
            self.assertEqual(sk.dataset.paths, data.all_sketches_path)
            self.assertEqual(ph.dataset.paths, data.all_photo_paths)
            report = SeenReport(args, data)
            sketches, photos = torch.randn(5, 8), torch.randn(9, 8)
            with patch("torch.save", side_effect=AssertionError("Checkpoint written")):
                report.record("teacher", 1, sketches, photos, "cpu", training={"epoch": 1})
                report.record("student", 1, sketches, photos, "cpu")
                self.assertFalse(json.loads((report.directory / "metrics.json").read_text())["complete"])
                report.record("student", 2, sketches, photos, "cpu")
            self.assertEqual({p.name for p in report.directory.iterdir()}, {"metrics.json", "metrics.csv"})
            self.assertTrue(json.loads((report.directory / "metrics.json").read_text())["complete"])
            with (report.directory / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(r["stage"], r["epoch"]) for r in rows],
                             [("teacher", "1"), ("student", "1"), ("student", "2")])
            self.assertTrue(all(r["split"] == "seen" and r["sketches"] == "5"
                                and r["photos"] == "9" for r in rows))


if __name__ == "__main__":
    unittest.main()
