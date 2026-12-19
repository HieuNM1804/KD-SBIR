"""Check the across-dataset training paths without network or pretrained weights."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.nn import functional as F

from clip.model import CLIP
from src import model, train
from src.data_config import CROSS_DATASET_CLASSES, UNSEEN_CLASSES
from src.dataset import TrainDataset
from src.onehot import loss_fn, one_hot_pair_loss


def tiny_clip():
    return CLIP(16, 224, 2, 64, 112, 77, 49408, 64, 1, 1)


def args_for(folder, *options):
    return train.parse_args([
        "--root", str(Path(folder) / "source"),
        "--target_root", str(Path(folder) / "target"),
        "--target_dataset", "quickdraw",
        "--batch_size", "2", "--workers", "0", "--no_progress", *options,
    ])


def create_data(folder):
    for dataset, names in (
        ("source", ("cat", "dog", "source_val")),
        ("target", CROSS_DATASET_CLASSES["sketchy_1", "quickdraw"]),
    ):
        for mode in ("sketch", "photo"):
            for i, category in enumerate(names):
                p = Path(folder) / dataset / mode / category
                p.mkdir(parents=True)
                Image.new("RGB", (16, 16), (i * 20, 100, 100)).save(p / "0.png")


class AcrossModes(unittest.TestCase):
    def test_default_is_direct_and_cache_flags_do_not_enable_teacher(self):
        args = args_for("data", "--teacher_pretrain_epochs", "4",
                        "--teacher_cache_path", "fake.pt", "--rebuild_teacher_cache")
        self.assertEqual((args.mode, args.backbone), ("onehot", "ViT-B/32"))
        self.assertEqual((args.teacher_pretrain_epochs, args.teacher_cache_path,
                          args.rebuild_teacher_cache), (0, "", False))
        self.assertEqual((args.lambda_domain, args.lambda_modality), (2., 2.))
        self.assertEqual((args.kd_temperature, args.photo_text_kd_temperature,
                          args.sketch_text_kd_temperature), (.07, .15, .02))
        kd = args_for("data", "--mode", "kd")
        self.assertEqual(kd.teacher_pretrain_epochs, 1)
        self.assertNotEqual(kd.exp_name, args.exp_name)

    def test_diagonal_targets_and_all_seen_class_ce(self):
        args = args_for("data")
        generator = torch.Generator().manual_seed(42)
        sk, ph, st, pt = [torch.randn(n, 8, generator=generator) for n in (3, 3, 5, 5)]
        labels = torch.tensor([4, 4, 1])
        actual, parts = loss_fn(args, (ph, sk, st, pt, labels))
        logits = F.cosine_similarity(sk[:, None], ph[None], dim=-1) / .07
        expected = -logits.log_softmax(-1).diag().mean()
        torch.testing.assert_close(parts["domain_ce"], expected)
        sk_ce = F.cross_entropy(F.cosine_similarity(sk[:, None], st[None], dim=-1) / .02, labels)
        ph_ce = F.cross_entropy(F.cosine_similarity(ph[:, None], pt[None], dim=-1) / .15, labels)
        torch.testing.assert_close(actual, 2 * expected + 2 * (sk_ce + ph_ce))
        # Swapping two same-class candidates breaks both pair matches.
        self.assertFalse(torch.isclose(expected, one_hot_pair_loss(sk, ph[[1, 0, 2]])))

    def test_kd_still_uses_cached_teacher_targets_and_same_sample_pairs(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            UNSEEN_CLASSES, {"sketchy_1": ["source_val"]}
        ):
            create_data(folder)
            direct = TrainDataset(args_for(folder))
            args = args_for(folder, "--mode", "kd")
            kd = TrainDataset(args)
            self.assertEqual(len(direct[0]), 3)
            self.assertEqual(len(kd[0]), 5)
            for a, b in zip(direct[0][:2], kd[0][:2]):
                torch.testing.assert_close(a, b)
            self.assertEqual(direct[0][-1], kd[0][-1])
            self.assertEqual(direct.all_categories, ["cat", "dog"])
            args.teacher_cache_path = str(Path(folder) / "test-cache.pt")
            Path(args.teacher_cache_path).touch()
            with patch.object(model, "_load_clip_model", return_value=tiny_clip()):
                net = model.ZS_SBIR(args, kd.all_categories)
            net.log = lambda *a, **kw: None
            features = [torch.randn(2, 8) for _ in range(4)]
            torch.save(dict(
                metadata=net.model._teacher_cache_metadata(kd),
                teacher_sketch_features=features[0], teacher_photo_features=features[1],
                teacher_sketch_text=features[2], teacher_photo_text=features[3],
            ), args.teacher_cache_path)
            net.cache_teacher_features(kd, None, None, 2, 0, False)
            batch = next(iter(torch.utils.data.DataLoader(kd, batch_size=2)))
            loss = net.training_step(batch, 0)
            expected, _ = model.kd_loss_fn(args, net(batch))
            torch.testing.assert_close(loss, expected)
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(loss.item(), 0)

    def test_onehot_uses_source_only_until_final_evaluation(self):
        from pytorch_lightning import Trainer

        def cpu_trainer(**kwargs):
            kwargs.update(accelerator="cpu", logger=False, enable_model_summary=False,
                          num_sanity_val_steps=0)
            return Trainer(**kwargs)

        calls = []

        def scores(sketch, photo, query_labels, gallery_labels, dataset):
            calls.append((dataset, len(sketch), len(photo)))
            precision = [.8, .8, .95][len(calls) - 1]
            return torch.tensor(.5), torch.tensor(precision), 0, 100

        with tempfile.TemporaryDirectory() as folder, patch.dict(
            UNSEEN_CLASSES, {"sketchy_1": ["source_val"]}
        ):
            create_data(folder)
            args = args_for(folder, "--epochs", "2")
            callbacks = train.checkpoint_callbacks(Path(folder) / "checkpoints")
            with (
                patch.object(model, "_load_clip_model", return_value=tiny_clip()),
                patch.object(model, "_load_teacher", side_effect=AssertionError),
                patch.object(model, "_persistent_teacher_cache_available", side_effect=AssertionError),
                patch.object(model.ZS_SBIR, "cache_teacher_features", side_effect=AssertionError),
                patch.object(train, "configure_teacher_cache", side_effect=AssertionError),
                patch.object(train, "Trainer", side_effect=cpu_trainer),
                patch.object(train, "checkpoint_callbacks", return_value=callbacks),
                patch.object(model, "_retrieval_metrics", side_effect=scores),
                redirect_stdout(io.StringIO()),
            ):
                report = train.run(args)
            self.assertEqual(calls, [("sketchy_1", 1, 1)] * 2 + [("cross_dataset", 11, 11)])
            self.assertEqual(report["source_best_epoch"], 1)
            self.assertAlmostEqual(report["source_best_precision"], .8)
            self.assertAlmostEqual(report["target_P@100"], .95)
            self.assertEqual(args.dataset, "sketchy_1")
            output = Path(report["source_best_checkpoint"]).with_suffix(".target.json")
            self.assertEqual(report, json.loads(output.read_text()))
            last = torch.load(report["source_last_checkpoint"], map_location="cpu", weights_only=True)
            self.assertEqual(last["epoch"], 1)
            self.assertEqual(last["hyper_parameters"]["mode"], "onehot")
            self.assertFalse(any("teacher" in name for name in last["state_dict"]))


if __name__ == "__main__":
    unittest.main()
