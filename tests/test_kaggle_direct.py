import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import json

from PIL import Image
import numpy as np
import torch

from clip.model import CLIP
from src import depth_supervision as runner
from src.adaptation_sweep import Evaluation, loader
from src.data_config import UNSEEN_CLASSES
from src.dataset import TrainDataset
from src.image_cache import attach_cache, normalization_table, to_device
from src.parallel_direct import partition, WorkerReport


class KaggleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        rng = np.random.default_rng(41)
        for cls in ("cat", "dog", "bat", "cow"):
            for mode in ("sketch", "photo"):
                folder = self.root / mode / cls
                folder.mkdir(parents=True)
                for i in range(3):
                    pixels = rng.integers(0, 256, (33, 47, 3), dtype=np.uint8)
                    image = Image.fromarray(pixels)
                    if mode == "sketch":
                        image.convert("L").save(folder / f"{i}.png")
                    else:
                        image.save(folder / f"{i}.jpg")
        classes = patch.dict(UNSEEN_CLASSES, {"sketchy_2": ["bat", "cow"]})
        classes.start()
        self.addCleanup(classes.stop)
        self.args = runner.arguments([
            "--root", tmp.name, "--output_dir", str(self.root / "results"),
            "--runs", "onehot_3", "onehot_6", "onehot_9", "onehot_12",
            "--skip_seen_eval", "--image_cache_dir", str(self.cache),
            "--workers", "0", "--cache_workers", "3", "--batch_size", "4",
            "--epochs", "2", "--test_batch_size", "4", "--no_progress",
        ])
        self.args.max_size = 16

    def test_cache_matches_raw_pairs_unseen_and_reopens_without_decoding(self):
        args = self.args
        data = TrainDataset(args)
        evaluation = Evaluation(args, data)
        self.assertEqual([len(d) for d in evaluation.datasets.values()], [6, 6])
        raw = [next(iter(loader(args, data, True)))]
        raw.extend(d[2] for d in evaluation.datasets.values())
        attach_cache(args, data, evaluation)
        self.assertEqual(data.cache.path.stat().st_size, 24 * 16 * 16 * 3)
        table = normalization_table("cpu")
        with patch("PIL.Image.open", side_effect=AssertionError("Unexpected decode")):
            attach_cache(args, data, evaluation)
            cached = next(iter(loader(args, data, True)))
            for expected, item in zip(raw[0], cached):
                torch.testing.assert_close(to_device(item, "cpu", table), expected, rtol=0, atol=0)
            for expected, dataset in zip(raw[1:], evaluation.datasets.values()):
                actual = to_device(dataset[2][None], "cpu", table)[0]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            reopened = pickle.loads(pickle.dumps(data.cache))
            self.assertIsNone(reopened._map)
            torch.testing.assert_close(reopened[data.all_photo_paths[0]], data.cache[data.all_photo_paths[0]])

    def test_resume_after_partial_image(self):
        args = self.args
        data = TrainDataset(args)
        evaluation = Evaluation(args, data)
        attach_cache(args, data, evaluation)
        path = data.cache.path
        full = path.read_bytes()
        path.replace(path.with_suffix(".part"))
        path.with_suffix(".part").write_bytes(full[:3 * 16 * 16 + 9])
        attach_cache(args, data, evaluation)
        self.assertEqual(path.read_bytes(), full)

    def test_direct_skip_seen_and_normal_match_unseen(self):
        args = self.args
        args.runs = ["onehot_3"]
        def small(_):
            return CLIP(16, 16, 3, 64, 8, 77, 49408, 64, 1, 1)
        with patch("src.adaptation_sweep._load_clip_model", side_effect=small), \
                patch("src.controls._load_teacher", side_effect=AssertionError("Teacher loaded")):
            fast = runner.run(args, torch.device("cpu"))
            args.skip_seen_eval = False
            args.image_cache_dir = None
            normal = runner.run(args, torch.device("cpu"))
        self.assertEqual(len(fast.history), 2)
        for a, b in zip(fast.history, normal.history):
            self.assertNotIn("seen_mAP", a)
            for key in ("loss", "steps", "unseen_mAP", "unseen_precision"):
                self.assertEqual(a[key], b[key])
        with ZipFile(fast.archive) as z:
            self.assertTrue(json.loads(z.read("results.json"))["complete"])
            self.assertIn("comparison.png", z.namelist())

    def test_dual_assignment_and_out_of_order_updates(self):
        args = self.args
        args.gpus = 2
        groups = [["onehot_3", "onehot_12"], ["onehot_6", "onehot_9"]]
        self.assertEqual(partition({name: runner.conditions()[name] for name in args.runs}), groups)

        def simulate(report, worker, params):
            from queue import Queue
            queue = Queue()
            reporter = WorkerReport(queue)
            cfg, jobs, plan, data, evaluation = params
            self.assertEqual(jobs, groups)
            self.assertIsNotNone(data.cache)
            self.assertFalse(evaluation.loaders)
            for group in reversed(jobs):
                for key in group:
                    reporter.check_initialization(key, plan[key]["depth"])
                    for epoch in (1, 2):
                        scores = {"unseen": dict(map_at=200, p_at=200, mAP=.4 * epoch, precision=.5 / epoch)}
                        reporter.record(key, epoch, scores, {"loss": 2. / epoch})
            while not queue.empty():
                event, payload = queue.get()
                if event == "epoch":
                    report.record(*payload)
                else:
                    report.check_initialization(*payload)

        with patch("clip.clip.download_model"), patch("torch.cuda.get_device_name", return_value="test"), \
                patch("src.parallel_direct.collect_workers", side_effect=simulate):
            report = runner.run(args, torch.device("cpu"))
        with ZipFile(report.archive) as z:
            result = json.loads(z.read("results.json"))
            self.assertTrue(result["complete"])
            self.assertEqual([s["point"] for s in result["summary"]], args.runs)
            self.assertEqual(len(result["history"]), 8)
            for row in result["summary"]:
                self.assertEqual(row["best_epoch"], 1)
                self.assertEqual(row["last_unseen_mAP"], .8)
