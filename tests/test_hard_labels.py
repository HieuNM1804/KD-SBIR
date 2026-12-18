from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from src.losses import loss_fn, one_hot_pair_loss


class HardLabelTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(19)
        self.sk, self.ph, self.st, self.pt = [
            torch.randn(n, 7, generator=rng) for n in (3, 3, 5, 5)
        ]
        self.y = torch.tensor([4, 4, 1])
        self.cfg = SimpleNamespace(
            lambda_domain=3., lambda_modality=2., kd_temperature=.07,
            sketch_text_kd_temperature=.02, photo_text_kd_temperature=.15,
        )

    def test_one_hot_values_and_gradients(self):
        sk, ph = self.sk.requires_grad_(), self.ph.requires_grad_()
        logits = F.cosine_similarity(sk[:, None], ph[None], dim=-1) / .13
        expected = -(torch.eye(3) * logits.log_softmax(dim=1)).sum(dim=1).mean()
        loss = one_hot_pair_loss(sk, ph, temperature=.13)
        torch.testing.assert_close(loss, expected)
        for a, b in zip(torch.autograd.grad(loss, (sk, ph)),
                        torch.autograd.grad(expected, (sk, ph))):
            torch.testing.assert_close(a, b)
            self.assertGreater(a.norm().item(), 0)

    def test_swapping_two_same_class_photos_changes_the_target_match(self):
        self.cfg.lambda_modality = 0
        sk = torch.eye(3)
        _, aligned = loss_fn(self.cfg, (sk, sk, None, None, self.y))
        _, swapped = loss_fn(self.cfg, (sk[[1, 0, 2]], sk, None, None, self.y))
        # The first two samples are cats. Both lose 1 / temperature in target score.
        delta = swapped['domain_ce'] - aligned['domain_ce']
        self.assertAlmostEqual(delta.item(), 2 / (3 * self.cfg.kd_temperature), places=5)

    def test_one_class_still_has_only_diagonal_positives(self):
        self.cfg.lambda_modality = 0
        batch = (self.ph, self.sk, None, None, torch.zeros_like(self.y))
        _, parts = loss_fn(self.cfg, batch)
        logits = F.cosine_similarity(self.sk[:, None], self.ph[None], dim=-1) / .07
        torch.testing.assert_close(parts['domain_ce'], -logits.log_softmax(1).diag().mean())

    def test_reject_unpaired_batches(self):
        with self.assertRaisesRegex(ValueError, 'one photo per sketch'):
            one_hot_pair_loss(self.sk[:2], self.ph)

    def test_combined_loss_with_all_seen_classes_and_separate_temperatures(self):
        photo, sketch = self.ph.requires_grad_(), self.sk.requires_grad_()
        total, parts = loss_fn(self.cfg, (photo, sketch, self.st, self.pt, self.y))
        domain = one_hot_pair_loss(sketch, photo)
        photo_scores = F.cosine_similarity(photo[:, None], self.pt[None], dim=-1)
        sketch_scores = F.cosine_similarity(sketch[:, None], self.st[None], dim=-1)
        ce_photo = F.cross_entropy(photo_scores / .15, self.y)
        ce_sketch = F.cross_entropy(sketch_scores / .02, self.y)
        expected = 3 * domain + 2 * (ce_photo + ce_sketch)
        torch.testing.assert_close(parts['domain_ce'], domain)
        torch.testing.assert_close(parts['modality_ce'], ce_photo + ce_sketch)
        torch.testing.assert_close(total, expected)
        total.backward()
        for x in (photo, sketch):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.norm().item(), 0)

    def test_domain_only_does_not_need_text(self):
        self.cfg.lambda_modality = 0
        total, parts = loss_fn(self.cfg, (self.ph, self.sk, None, None, self.y))
        self.assertEqual(parts['modality_ce'].item(), 0)
        torch.testing.assert_close(total, 3 * one_hot_pair_loss(self.sk, self.ph))

    def test_modality_only(self):
        self.cfg.lambda_domain = 0
        total, parts = loss_fn(self.cfg, (self.ph, self.sk, self.st, self.pt, self.y))
        self.assertEqual(parts['domain_ce'].item(), 0)
        self.assertGreater(total.item(), 0)
        torch.testing.assert_close(total, 2 * parts['modality_ce'])


class StudentTests(unittest.TestCase):
    def test_frozen_clip_and_independent_prompts(self):
        from clip.model import CLIP
        from src.model import CustomCLIP

        for weight in (0., 2.):
            with self.subTest(lambda_modality=weight), torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                cfg = SimpleNamespace(
                    seed=42, n_ctx_visual=3, prompt_depth=2, lambda_domain=2.,
                    lambda_modality=weight, kd_temperature=.07,
                    photo_text_kd_temperature=.15, sketch_text_kd_temperature=.02,
                )
                clip = CLIP(16, 224, 2, 64, 112, 77, 49408, 64, 1, 1)
                model = CustomCLIP(cfg, clip, ['cat', 'dog', 'hare']).train()
                self.assertFalse(clip.training)
                self.assertFalse(any(p.requires_grad for p in clip.parameters()))
                images = torch.randn(6, 3, 224, 224)
                labels = torch.tensor([0, 0, 1])
                features = model((images[:3], images[3:], labels))
                torch.testing.assert_close(features[-1], labels)
                for text in features[2:4]:
                    if weight:
                        self.assertEqual(text.shape, (3, 16))
                        self.assertFalse(text.requires_grad)
                    else:
                        self.assertIsNone(text)
                loss, _ = loss_fn(cfg, features)
                loss.backward()
                for prompts in (model.sketch_visual_prompt, model.photo_visual_prompt):
                    for param in prompts.parameters():
                        self.assertTrue(torch.isfinite(param.grad).all())
                        self.assertGreater(param.grad.norm().item(), 0)
                self.assertTrue(all(p.grad is None for p in clip.parameters()))


if __name__ == '__main__':
    unittest.main()
