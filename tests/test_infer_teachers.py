import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from src import infer_teachers as app
from src.retrieval import UNSEEN_CLASSES, _retrieval_metrics


class Visual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 3, 1)

    def forward(self, x):
        assert torch.is_inference_mode_enabled() and not self.training
        assert not any(p.requires_grad for p in self.parameters())
        assert x.shape[1:] == (3, 224, 224)
        return x.mean((2, 3))


class TeacherTests(unittest.TestCase):
    def test_matrix_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = app.parse_args(["--device", "cpu", "--workers", "0", "--output-dir", tmp])
            self.assertEqual(len(args.teachers), 5)
            self.assertNotIn("openai_b32", args.teachers)
            self.assertEqual(set(args.datasets), set(UNSEEN_CLASSES))
            for name in args.datasets:
                setattr(args, name + "_root", root)
            for mode in ("sketch", "photo"):
                for i, category in enumerate(("first", "second")):
                    folder = root / mode / category
                    folder.mkdir(parents=True)
                    Image.new("RGB", (5, 5), ("red", "blue")[i]).save(folder / "0.png")
            def loader(*_):
                return Visual().eval().requires_grad_(False)
            with patch.dict(UNSEEN_CLASSES, {k: ["first", "second"] for k in args.datasets}), \
                    patch.object(app, "load_teacher", side_effect=loader) as load:
                rows = app.run(args)
            self.assertEqual(load.call_count, 5)
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(r["mAP"] == 1 and r["gallery"] == 2 for r in rows))
            self.assertEqual(json.loads(next(root.rglob("results.json")).read_text()), rows)
            with next(root.rglob("results.csv")).open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 20)

    def test_cutoffs_and_exclusion(self):
        photos = torch.tensor([[1., 0.]] * 200 + [[0., 1.]])
        labels = torch.tensor([1] * 200 + [0])
        for name, cutoffs in dict(sketchy_1=(0, 100), sketchy_2=(200, 200),
                                  tuberlin=(0, 100), quickdraw=(0, 200)).items():
            ap, p, mk, pk = _retrieval_metrics(photos[:1], photos, labels[-1:], labels, name)
            self.assertEqual((mk, pk), cutoffs)
            self.assertEqual(p.item(), 0)
            self.assertAlmostEqual(ap.item(), 0 if mk else 1 / 201)

    def test_weight_identity_and_freeze(self):
        import open_clip
        from types import SimpleNamespace
        with patch.object(app, "checkpoint_path", return_value=Path("weights.bin")), \
                patch.object(open_clip, "create_model", side_effect=lambda *a, **k:
                             SimpleNamespace(visual=Visual())) as create:
            for key in app.TEACHERS:
                model = app.load_teacher(key, None, torch.device("cpu"))
                self.assertFalse(model.training)
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                self.assertEqual(create.call_args.kwargs["force_quick_gelu"],
                                 key in {"openai_l14", "metaclip_l14", "dfn5b_h14"})

    def test_missing_classes_and_wrong_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                app.validation_loaders(root, "quickdraw", 4, 0, torch.device("cpu"))
            key = "dfn5b_h14"
            (root / key).mkdir()
            (root / key / app.TEACHERS[key]["filename"]).write_bytes(b"incorrect")
            with self.assertRaises(ValueError):
                app.checkpoint_path(key, root)
