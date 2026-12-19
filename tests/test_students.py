"""Run without downloading any of the five checkpoints."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from src.dataset import image_paths
from src.losses import loss_fn
from src.model import CustomCLIP
from src.students import STUDENTS, student_weights
from src.tinyclip_student import TinyCLIPStudent
from src.train import checkpoint_callbacks, parse_args


class StudentSelectionTests(unittest.TestCase):
    def args(self, *extra):
        return parse_args(["--root", "data", *extra])

    def test_five_students_and_supervised_defaults(self):
        args = self.args()
        self.assertEqual((args.student, args.dataset, args.epochs, args.batch_size),
                         ("openai_b32", "sketchy_2", 5, 64))
        self.assertEqual((args.lr, args.momentum, args.weight_decay, args.seed),
                         (.11, .95, .0001, 42))
        self.assertEqual((args.lambda_domain, args.lambda_modality, args.kd_temperature,
                          args.photo_text_kd_temperature, args.sketch_text_kd_temperature),
                         (2., 2., .07, .15, .02))
        widths = {"openai_b32": 768, "tinyclip61m": 640, "tinyclip45m": 549,
                  "tinyclip40m": 512, "tinyclip22m": 370}
        self.assertEqual({k: spec.width for k, spec in STUDENTS.items()}, widths)
        for key, spec in STUDENTS.items():
            args = self.args("--student", key)
            self.assertEqual(self.args("--backbone", spec.name).student, key)
            self.assertEqual(args.exp_name, f"direct_{key}_sketchy_2")
        self.assertEqual(self.args("--student", "45m").student, "tinyclip45m")
        self.assertEqual(self.args("--student", "TinyCLIP-61M").student, "tinyclip61m")
        self.assertEqual(self.args("--student", "CLIP ViT-B/32").student, "openai_b32")

    def test_invalid_names_and_multiple_students(self):
        for options in (["--student", "8m"], ["--student", "22m", "45m"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.args(*options)

    def test_only_selected_weights_and_exact_revisions(self):
        for key, spec in STUDENTS.items():
            if key == "openai_b32":
                continue
            with patch("src.students._verified_file") as download:
                student_weights(key)
                self.assertEqual(download.call_count, 3 if spec.revision else 1)
                calls = [call.args for call in download.call_args_list]
                self.assertTrue(any(checksum == spec.sha256 for _, checksum, _ in calls))
                for path, _, url in calls:
                    self.assertIn(key, path.parts)
                    if spec.revision:
                        self.assertIn(spec.revision, url)
                    else:
                        self.assertIn("TinyCLIP-auto-ViT-", url)

    def test_wrong_offline_weights_fail_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch("torch.hub.download_url_to_file") as fetch:
            bad = Path(tmp) / "wrong.pt"
            bad.write_bytes(b"wrong checkpoint")
            for key in ("openai_b32", "tinyclip22m", "tinyclip45m"):
                with self.assertRaisesRegex(ValueError, "damaged"):
                    student_weights(key, bad)
            for key in ("tinyclip40m", "tinyclip61m"):
                with self.assertRaises(FileNotFoundError):
                    student_weights(key, tmp)
            fetch.assert_not_called()

    def test_nested_contact_sheet_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sketch" / "cow"
            (folder / "_contact_sheets").mkdir(parents=True)
            Image.new("RGB", (5, 5)).save(folder / "cow.PNG")
            (folder / "notes.txt").write_text("notes")
            self.assertEqual(image_paths(tmp, "sketch", "cow"), [str(folder / "cow.PNG")])


class CheckpointTests(unittest.TestCase):
    def test_last_advances_independently_of_best(self):
        import pytorch_lightning as pl
        from torch.utils.data import DataLoader

        class Student(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(()))

            def training_step(self, batch, batch_idx):
                self.log("precision", (0.8, 0.8, 0.7)[self.current_epoch],
                         on_step=False, on_epoch=True, batch_size=1)
                return self.weight.square()

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=.1)

        with tempfile.TemporaryDirectory() as tmp:
            best, last = checkpoint_callbacks(tmp)
            trainer = pl.Trainer(
                accelerator="cpu", devices=1, max_epochs=3, callbacks=[best, last],
                logger=False, enable_model_summary=False, enable_progress_bar=False,
            )
            trainer.fit(Student(), DataLoader(torch.ones(1)))
            first = torch.load(best.best_model_path, map_location="cpu", weights_only=True)
            final = torch.load(last.best_model_path, map_location="cpu", weights_only=True)
            self.assertEqual(Path(last.best_model_path).name, "last.ckpt")
            self.assertEqual((first["epoch"], final["epoch"]), (0, 2))
            self.assertEqual(len(list(Path(tmp).glob("*.ckpt"))), 2)
            self.assertLess(final["state_dict"]["weight"], first["state_dict"]["weight"])


class TinyCLIPPromptTests(unittest.TestCase):
    def test_hf_text_and_visual_prompts(self):
        from transformers import CLIPConfig, CLIPModel

        config = CLIPConfig(
            projection_dim=16,
            vision_config=dict(image_size=32, patch_size=16, hidden_size=32,
                               intermediate_size=64, num_hidden_layers=2, num_attention_heads=4),
            text_config=dict(vocab_size=100, max_position_embeddings=6, hidden_size=32,
                             intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                             bos_token_id=1, eos_token_id=99, pad_token_id=0),
        )

        def tokenize(texts, **options):
            return {"input_ids": torch.tensor([[1, 3 if "photo" in s else 4, 7+i, 99, 0, 0]
                                                for i, s in enumerate(texts)])}

        tower = TinyCLIPStudent(CLIPModel(config), tokenize, huggingface=True)
        x = torch.randn(3, 3, 32, 32)
        self.check_training(tower, x)
        with torch.no_grad():
            expected = tower.model.visual_projection(tower.model.vision_model(x).pooler_output)
            torch.testing.assert_close(tower.visual(x), expected)

    def test_pruned_width_and_prompts(self):
        # A reduced, sequence-first visual tower isolates the pruned adapter.
        from clip.model import CLIP
        backbone = CLIP(16, 32, 2, 64, 16, 6, 100, 64, 1, 1)
        backbone.visual.conv1.out_channels = 768
        backbone.text_encoder_without_ddp = SimpleNamespace(context_length=6)

        def tokenize(texts, context_length):
            return torch.tensor([[1, 3 if "photo" in s else 4, 7+i, 99, 0, 0]
                                 for i, s in enumerate(texts)])

        tower = TinyCLIPStudent(backbone, tokenize, huggingface=False)
        self.assertEqual(tower.visual_width, 64)
        x = torch.randn(3, 3, 32, 32)
        self.check_training(tower, x)
        with torch.no_grad():
            torch.testing.assert_close(tower.visual(x), backbone.visual(x))

    def check_training(self, tower, x):
        args = parse_args(["--root", "data", "--prompt_depth", "2"])
        net = CustomCLIP(args, tower, ["cat", "dog", "car"]).train()
        self.assertFalse(tower.training)
        out = net((x, x.flip(0), torch.tensor([0, 0, 1])))
        self.assertEqual(out[2].shape, (3, 16))
        self.assertFalse(torch.equal(out[2], out[3]))
        loss, parts = loss_fn(args, out)
        torch.testing.assert_close(loss, 2 * (parts["domain_ce"] + parts["modality_ce"]))
        loss.backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in tower.parameters()))
        for bank in (net.photo_visual_prompt, net.sketch_visual_prompt):
            for param in bank.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.norm().item(), 0.)


if __name__ == "__main__":
    unittest.main()
