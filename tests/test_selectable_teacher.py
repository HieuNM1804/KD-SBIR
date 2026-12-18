"""Offline checks for the teacher CLI, checkpoint routing and prompt cache."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import open_clip
import torch

from src import model
from src.teachers import TEACHERS
from src.train import parse_args


class SelectableTeacherTests(unittest.TestCase):
    def args(self, *options):
        return parse_args(["--root", "dataset", *options])

    def test_defaults_and_single_teacher_selection(self):
        args = self.args()
        self.assertEqual(args.teacher, "dfn5b_h14")
        self.assertEqual(args.teacher_pretrain_epochs, 1)
        self.assertEqual((args.lambda_domain, args.lambda_modality), (2., 2.))
        self.assertEqual(args.backbone, "ViT-B/32")
        for options in (["--teacher", "unknown"], ["--teacher_pretrain_epochs", "-1"],
                        ["--teacher", "openai_b32", "openai_l14"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.args(*options)

    def test_original_weights_ignore_even_an_existing_tuned_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tuned.pt"
            path.touch()
            args = self.args("--teacher", "openai_b32", "--teacher_cache_path", str(path))
            with patch.object(open_clip, "load_openai_model") as load, \
                    patch.object(model.clip, "download_model", return_value="weights.pt") as weights:
                self.assertTrue(model._persistent_teacher_cache_available(args))
                self.assertIsNone(model._load_teacher(args))
                load.assert_not_called()
                weights.assert_not_called()

                args.teacher_pretrain_epochs = 0
                self.assertFalse(model._persistent_teacher_cache_available(args))
                load.return_value.visual.output_dim = 512
                teacher = model._load_teacher(args)
                self.assertIs(teacher, load.return_value)
                weights.assert_called_once_with("ViT-B/32")
                load.assert_called_once_with("weights.pt", precision="fp16", device=model.device)
                self.assertIsNone(model._build_teacher_prompts(args, teacher))
                teacher.eval.return_value.requires_grad_.assert_called_once_with(False)

    def test_openclip_tags_and_activations(self):
        expected = {
            "dfn5b_h14": ("ViT-H-14-quickgelu", "dfn5b", True),
            "dfn2b_l14": ("ViT-L-14", "dfn2b_s39b", False),
            "laion_h14": ("ViT-H-14", "laion2b_s32b_b79k", False),
            "metaclip_l14": ("ViT-L-14", "metaclip_fullcc", True),
            "openai_l14": ("ViT-L-14", "openai", True),
        }
        self.assertEqual(set(TEACHERS), set(expected) | {"openai_b32"})
        for key, (name, tag, quick) in expected.items():
            with self.subTest(key=key), patch.object(open_clip, "create_model") as create, \
                    patch.object(open_clip, "get_tokenizer") as tokenizer:
                args = self.args("--teacher", key)
                create.return_value.visual.output_dim = open_clip.get_model_config(name)["embed_dim"]
                teacher = model._load_teacher(args)
                create.assert_called_once_with(
                    name, pretrained=tag, force_quick_gelu=quick,
                    precision="fp16", device=model.device,
                )
                teacher.eval.return_value.requires_grad_.assert_called_once_with(False)
                tokenizer.assert_called_once_with(name)
                self.assertIs(teacher.text_tokenizer, tokenizer.return_value)

    def test_each_teacher_gets_a_separate_cache_even_for_same_width(self):
        data = SimpleNamespace(
            max_size=224, all_categories=["cat"],
            all_sketches_path=["dataset/sketch/cat/s.png"],
            all_photo_paths=["dataset/photo/cat/p.jpg"],
        )
        paths = set()
        for key, spec in TEACHERS.items():
            args = self.args("--teacher", key)
            cfg = model._teacher_training_config(args)
            self.assertEqual(cfg["teacher_output_dim"], spec.output_dim)
            self.assertEqual(cfg["teacher_pretrained"], spec.pretrained)
            paths.add(model.default_teacher_cache_path(args, data))
        self.assertEqual(len(paths), len(TEACHERS))

    def test_raw_and_prompted_output_shapes_without_downloading_weights(self):
        # Construct the full architectures on the meta device for shape checks.
        for key, spec in TEACHERS.items():
            args = self.args("--teacher", key)
            arch = open_clip.get_model_config(spec.model)
            cfg = open_clip.get_pretrained_cfg(spec.model, spec.pretrained)
            with self.subTest(key=key), torch.device("meta"):
                teacher = open_clip.CLIP(
                    embed_dim=arch["embed_dim"], vision_cfg=arch["vision_cfg"],
                    text_cfg=arch["text_cfg"], quick_gelu=cfg.get("quick_gelu", False),
                ).eval().requires_grad_(False)
                prompts = model._build_teacher_prompts(args, teacher)
                images = torch.zeros(2, 3, 224, 224)
                tokens = torch.zeros(2, 77, dtype=torch.long)
                for output in (teacher.encode_image(images), teacher.encode_text(tokens),
                               prompts(images, "photo"), prompts(images, "sketch")):
                    self.assertEqual(tuple(output.shape), (2, spec.output_dim))


if __name__ == "__main__":
    unittest.main()
