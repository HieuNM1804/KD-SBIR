"""Offline checks. No training, upstream downloads or dataset required."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

from clip.model import VisionTransformer
from src import benchmark_sketchy2 as bench
from src.benchmark_baselines import SOURCES, CachedSeCo, baseline, baseline_flops, upstream_files
from src.benchmark_report import HEADERS, LABELS
from src.cost_prompts import PromptedStudent
from src.data_config import UNSEEN_CLASSES
from src.encoder_cost_models import SPECS, parameter_counts, vit_flops
from src.sketchy_latency import (
    build_gallery, make_protocol, measure_e2e, preprocessing, profile_flops, retrieve, statistics_ms,
    synthetic_gallery,
)


class ColorModel(nn.Module):
    def forward(self, x, modality):
        return x.mean(dim=(-2, -1))


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        for i in range(104):
            (cls.root / "sketch" / f"seen_{i}").mkdir(parents=True)
        sample = Image.new("RGB", (10, 10), color=(240, 10, 25))
        for category in UNSEEN_CLASSES["sketchy_2"]:
            for mode in ("photo", "sketch"):
                folder = cls.root / mode / category
                (folder / "_contact_sheets").mkdir(parents=True)
                (folder / "notes.txt").touch()
                for i in range(10):
                    sample.save(folder / f"{i}.png")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_protocol_is_shared_and_disjoint(self):
        p = make_protocol(self.root)
        self.assertEqual(len(p.photos), 210)
        self.assertEqual(len(p.seen), 104)
        self.assertFalse(set(p.seen) & set(UNSEEN_CLASSES["sketchy_2"]))
        self.assertEqual(len(set(p.queries)), 100)
        self.assertEqual(len(set(p.warmup)), 30)
        self.assertFalse(set(p.queries) & set(p.warmup))
        self.assertEqual(p.manifest(), make_protocol(self.root).manifest())
        self.assertEqual(p.photos, make_protocol(self.root, seed=7).photos)
        with self.assertRaises(ValueError):
            make_protocol(self.root, iterations=200)

    @torch.inference_mode()
    def test_real_files_cosine_topk_and_percentiles(self):
        protocol = make_protocol(self.root, 1, 2)
        device = torch.device("cpu")
        transform = preprocessing(True)
        model = ColorModel()
        gallery, _ = build_gallery(model, protocol.photos, transform, device, torch.float32, 32, 0)
        self.assertEqual(gallery.shape, (210, 3))
        gallery[2:] *= -1
        values, ids = retrieve(protocol.queries[0], model, transform, gallery, torch.float32)
        self.assertEqual(ids.shape, (1, 200))
        self.assertEqual(set(ids[0, :2].tolist()), {0, 1})
        self.assertTrue(torch.all(values[:, :-1] >= values[:, 1:]))
        stats = measure_e2e(model, protocol, transform, gallery, torch.float32)
        self.assertEqual(len(stats["samples_ms"]), 2)
        self.assertAlmostEqual(statistics_ms([1, 0, 4, 2, 3])["p95_ms"], 3.8)
        self.assertEqual(statistics_ms([9, 3])["p50_ms"], 6)

    def test_cpu_runner_and_partial_results(self):
        options = ["--root", str(self.root), "--output-dir", str(self.root / "out"),
                   "--models", "seco", "seco_cached", "--devices", "cpu", "--cpu-threads", "2",
                   "--cpu-precision", "fp32", "--e2e-device", "cpu", "--warmup", "1",
                   "--iterations", "2", "--cpu-iterations", "3", "--workers", "0"]
        meta = dict(parameters={"query_parameters": 5}, flops={"total": 10})
        variants = {"seco": (ColorModel(), meta), "seco_cached": (ColorModel(), meta)}
        variants["seco_cached"][0].max_error = {"sketch": 0.0, "photo": 0.0}
        with (patch.object(bench, "prepare", return_value={}),
              patch.object(bench, "load_group", return_value=variants),
              patch.object(bench, "profile_flops", return_value={"total": 10}),
              patch.object(bench, "build_gallery", wraps=build_gallery) as build,
              contextlib.redirect_stdout(io.StringIO())):
            bench.main(options)
            self.assertEqual(build.call_count, 1)
            with patch.object(bench, "measure_e2e", side_effect=ValueError("failure")):
                with self.assertRaisesRegex(ValueError, "failure"):
                    bench.main(options)
        success, partial = sorted((self.root / "out").iterdir())
        report = json.loads((success / "summary.json").read_text())
        self.assertTrue(report["complete"])
        self.assertEqual(report["models"]["seco_cached"]["gallery"]["encoded_by"], "seco")
        with (success / "benchmark.csv").open() as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0], list(HEADERS))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1][3], "")
        with (success / "samples.csv").open() as stream:
            samples = list(csv.DictReader(stream))
        paths = [row["query"] for row in samples if row["stage"] == "e2e"]
        self.assertEqual(paths, report["protocol"]["measured_paths"] * 2)
        self.assertEqual(len(paths), 4)
        self.assertEqual(len(samples), 10)
        failed = json.loads((partial / "summary.json").read_text())
        self.assertFalse(failed["complete"])
        self.assertIn("cpu", failed["models"]["seco"])
        self.assertIn("failure", failed["error"])

    def test_synthetic_gallery_norm_reproducibility_and_rng(self):
        state = torch.get_rng_state()
        x, _, digest = synthetic_gallery(512, torch.device("cpu"), 42)
        self.assertEqual(x.shape, (12552, 512))
        self.assertEqual(x.dtype, torch.float32)
        torch.testing.assert_close(x.norm(dim=1), torch.ones(12552))
        self.assertEqual(digest, synthetic_gallery(512, "cpu", 42)[2])
        self.assertNotEqual(digest, synthetic_gallery(512, "cpu", 43)[2])
        self.assertEqual(synthetic_gallery(1024, "cpu", 42)[0].shape, (12552, 1024))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_cpu_synthetic_e2e_only_real_sketches_without_photos(self):
        class SketchOnly(nn.Module):
            def forward(self, images, modality):
                if modality != "sketch":
                    raise AssertionError("Unexpected photo encoding")
                return images.mean((1, 2, 3))[:, None].expand(-1, 512)

        options = ["--root", str(self.root), "--output-dir", str(self.root / "synthetic"),
                   "--models", "clip_b32", "--cpu-threads", "2", "--e2e-device", "cpu",
                   "--synthetic-gallery", "--e2e-only", "--warmup", "1", "--e2e-iterations", "3"]
        model = SketchOnly()
        meta = dict(parameters={"query_parameters": 1}, flops={"total": 2})
        reference = make_protocol(self.root, 1, 3).queries
        photos = self.root / "photo"
        hidden = self.root / "hidden"
        photos.rename(hidden)
        try:
            with (patch.object(bench, "prepare", return_value={}),
                  patch.object(bench, "load_group", return_value={"clip_b32": (model, meta)}),
                  patch.object(bench, "profile_flops", side_effect=AssertionError("profile")),
                  patch.object(bench, "build_gallery", side_effect=AssertionError("photo gallery")),
                  patch.object(bench, "measure_encoder", side_effect=AssertionError("encoder")),
                  contextlib.redirect_stdout(io.StringIO())):
                bench.main(options)
        finally:
            hidden.rename(photos)
        output, = (self.root / "synthetic").iterdir()
        report = json.loads((output / "summary.json").read_text())
        self.assertTrue(report["complete"])
        self.assertEqual(report["config"]["devices"], ["cpu"])
        self.assertEqual(report["protocol"]["measured_paths"],
                         [p.relative_to(self.root).as_posix() for p in reference])
        self.assertEqual(report["protocol"]["gallery_paths"], [])
        self.assertEqual(report["protocol"]["gallery_size"], 12552)
        self.assertEqual(report["protocol"]["gallery_type"], "synthetic")
        self.assertEqual(report["models"]["clip_b32"]["gallery"]["dim"], 512)
        self.assertNotIn("cpu", report["models"]["clip_b32"])
        self.assertIn("synthetic vectors", (output / "benchmark.csv").read_text())
        self.assertNotIn("CPU encoder", (output / "benchmark.md").read_text())
        with (output / "samples.csv").open() as f:
            samples = list(csv.DictReader(f))
        self.assertEqual(len(samples), 3)
        self.assertTrue(all(row["stage"] == "e2e_synthetic" for row in samples))


class ModelTests(unittest.TestCase):
    def test_reference_counts_and_defaults(self):
        args = bench.parse_args([])
        self.assertEqual(args.models, list(LABELS))
        self.assertEqual((args.warmup, args.cpu_threads), (30, 8))
        self.assertEqual((args.gpu_iterations, args.cpu_iterations, args.e2e_iterations), (1000, 100, 1000))
        legacy = bench.parse_args(["--iterations", "7"])
        self.assertEqual((legacy.gpu_iterations, legacy.cpu_iterations, legacy.e2e_iterations), (7, 7, 7))
        custom = bench.parse_args(["--gpu-iterations", "9", "--iterations", "3", "--e2e-iterations", "8"])
        self.assertEqual((custom.gpu_iterations, custom.cpu_iterations, custom.e2e_iterations), (9, 3, 8))
        self.assertEqual((args.gpu_precision, args.cpu_precision), ("fp16", "fp16"))
        self.assertEqual(args.e2e_device, "cuda")
        for key, tokens, expected in [("clip_b32", 3, 9.339), ("tinyclip_61m", 3, 6.532),
                                      ("dfn5b_h14", 9, 346.686)]:
            self.assertEqual(round(vit_flops(SPECS[key], tokens)["total"] / 1e9, 3), expected)
        self.assertEqual(baseline_flops("clipat", 104), vit_flops(SPECS["clip_b32"], 3))
        self.assertEqual(baseline_flops("seco", 104)["total"], 630785679360)
        self.assertEqual(baseline_flops("seco_cached", 104)["total"], 9165144064)

    def test_main_prompted_vit_forward_and_profile(self):
        model = PromptedStudent(VisionTransformer(32, 8, 32, 2, 4, 16), 32, 2, 3, 2, 42)
        model.eval().requires_grad_(False)
        counts = parameter_counts(model)
        self.assertEqual(counts["query_parameters"], counts["vision_parameters"] + 3 * 32 * 2)
        spec = dict(patch=8, width=32, layers=2, mlp=128, dim=16)
        expected = vit_flops(spec, 3, 32)["total"]
        x = torch.randn(1, 3, 32, 32)
        self.assertEqual(profile_flops(model, x, expected)["total"], expected)
        self.assertFalse(torch.equal(model(x, "sketch"), model(x, "photo")))

    def test_reject_changed_upstream_before_loading(self):
        spec = SOURCES["clipat"]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "upstream" / "clipat" / spec["revision"] / "src/clip/model.py"
            f.parent.mkdir(parents=True)
            f.write_text("unexpected source")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                upstream_files(tmp, "clipat", False)

    @unittest.skipUnless(os.getenv("SBIR_TEST_MODELS"), "Optional local upstream integration test")
    @torch.inference_mode()
    def test_pinned_originals_and_cache_parity(self):
        root = Path(os.environ["SBIR_TEST_MODELS"])
        x = torch.randn(1, 3, 224, 224)
        for key in ("clipat", "seco"):
            model = baseline(key, upstream_files(root, key, False), root / "clip_b32/ViT-B-32.pt",
                             ["horse", "bus"], torch.device("cpu"), "fp32", 42)
            self.assertEqual(model.counts()["query_parameters"],
                             {"clipat": 87851520, "seco": 156268289}[key])
            profile_flops(model, x, baseline_flops(key, 2)["total"])
            if key == "seco":
                cached = CachedSeCo(model, x)
                other = torch.randn_like(x)
                for modality in ("photo", "sketch"):
                    torch.testing.assert_close(cached(other, modality), model(other, modality))
                profile_flops(cached, x, baseline_flops("seco_cached", 2)["total"])


if __name__ == "__main__":
    unittest.main()
