"""Offline teacher/student comparison with real optimizers and tiny CLIP towers."""
import csv
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
import open_clip
import torch

from clip.model import CLIP
from src import controls
from src.data_config import UNSEEN_CLASSES


def small_run(test, runner, options, count, teacher_runs=1):
    with tempfile.TemporaryDirectory() as root:
        for i, cls in enumerate(("cat", "dog", "bat", "cow")):
            for mode in ("sketch", "photo"):
                folder = Path(root) / mode / cls
                folder.mkdir(parents=True)
                for j in range(3 if mode == "photo" else 2):
                    Image.new("RGB", (16, 16), (i * 50, j * 65, 80)).save(folder / f"{j}.png")
        args = runner.arguments(["--root", root, "--output_dir", str(Path(root) / "out"),
                                 "--workers", "0", "--epochs", "2", "--batch_size", "4",
                                 "--test_batch_size", "5", "--teacher_pretrain_batch_size", "4",
                                 "--teacher_prompt_depth", "2", "--no_progress", *options])
        args.max_size = 16

        def student(_):
            return CLIP(16, 16, 12, 64, 8, 77, 49408, 64, 1, 1)

        def teacher(_):
            model = open_clip.CLIP(
                embed_dim=32, vision_cfg=dict(image_size=16, width=64, layers=2, patch_size=8),
                text_cfg=dict(width=64, heads=1, layers=2),
            ).eval().requires_grad_(False)
            model.text_tokenizer = open_clip.get_tokenizer("ViT-B-32")
            return model

        original = controls.fit_student
        batches = []

        def check(cfg, name, data, text, *rest, **kwargs):
            use_teacher = kwargs["use_teacher"]
            test.assertEqual(text is not None, use_teacher)
            test.assertEqual(data.teacher_photo_features is not None, use_teacher)
            test.assertEqual(data.teacher_sketch_features is not None, use_teacher)
            batches.append(next(iter(controls_loader(cfg, data, training=True))))
            return original(cfg, name, data, text, *rest, **kwargs)

        from src.adaptation_sweep import loader as controls_loader
        with patch.dict(UNSEEN_CLASSES, {"sketchy_2": ["bat", "cow"]}), \
                patch.object(controls, "_load_teacher", side_effect=teacher) as load_teacher, \
                patch.object(controls, "fit_student", side_effect=check), \
                patch("src.adaptation_sweep._load_clip_model", side_effect=student) as load_student, \
                patch("torch.save", side_effect=AssertionError("Checkpoint write")):
            report = runner.run(args, torch.device("cpu"))
        test.assertEqual(load_teacher.call_count, teacher_runs)
        test.assertEqual(load_student.call_count, count)
        for batch in batches[1:]:
            for k in (0, 1, 4):
                torch.testing.assert_close(batch[k], batches[0][k])
        with ZipFile(report.archive) as z:
            test.assertIn("comparison.png", z.namelist())
            test.assertTrue(all(name.endswith((".json", ".csv", ".png")) for name in z.namelist()))
            result = json.loads(z.read("results.json"))
            test.assertTrue(result["complete"])
            test.assertEqual(len(result["summary"]), count)
            test.assertEqual(len(result["history"]), count * 2)
            test.assertEqual(result["teacher_scores"] is not None, bool(teacher_runs))
            if result["comparisons"]:
                rows = list(csv.DictReader(z.read("comparisons.csv").decode().splitlines()))
                test.assertEqual(len(rows), len(result["comparisons"]))
            for row in result["summary"]:
                epochs = [r for r in result["history"] if r["point"] == row["point"]]
                best = max(epochs, key=lambda r: r["unseen_precision"])
                test.assertEqual(row["best_epoch"], best["epoch"])
                test.assertEqual(row["student_seen_mAP"], best["seen_mAP"])
                test.assertEqual(row["last_unseen_mAP"], epochs[-1]["unseen_mAP"])
        return result
