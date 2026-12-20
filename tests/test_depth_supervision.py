import unittest
import torch
from torch.nn import functional as F

from src import depth_supervision as runner
from controls_fixture import small_run


class DepthTests(unittest.TestCase):
    def test_fixed_comparison_plan(self):
        args = runner.arguments(["--root", "."])
        self.assertEqual(len(args.runs), 9)
        self.assertEqual((args.lr, args.momentum, args.epochs), (.11, .95, 5))
        for name, spec in runner.conditions().items():
            if spec["use_teacher"]:
                self.assertIsNone(runner.make_objective(args, spec, "cpu"))
            else:
                self.assertEqual(spec["reference"], f"kd_{spec['depth']}")
        self.assertEqual([k for k in args.runs if k.startswith("multi")], ["multi_12"])

    def test_matches_direct_objectives_for_same_class_and_separate_text_temperatures(self):
        args = runner.arguments(["--root", "."])
        for mode in ("onehot", "multi"):
            objective = runner.make_objective(args, {"mode": mode}, "cpu")
            ps, sk = [torch.randn(3, 8, requires_grad=True) for _ in range(2)]
            st, pt = torch.randn(6, 8), torch.randn(6, 8)
            labels = torch.tensor([3, 3, 5])
            cd, cm = objective(args, (ps, sk, None, None, False, st, pt, None, None), labels)
            expected = torch.eye(3)
            if mode == "multi":
                expected[:2, :2] = .5
            logits = F.cosine_similarity(sk[:, None], ps[None], dim=-1) / .07
            torch.testing.assert_close(cd, F.cross_entropy(logits, expected))
            photo = F.cosine_similarity(ps[:, None], pt[None], dim=-1) / .15
            sketch = F.cosine_similarity(sk[:, None], st[None], dim=-1) / .02
            torch.testing.assert_close(cm, F.cross_entropy(photo, labels) + F.cross_entropy(sketch, labels))
            (cd + cm).backward()
            self.assertGreater(ps.grad.norm().item(), 0)
            self.assertGreater(sk.grad.norm().item(), 0)

    def test_no_teacher_even_loaded_for_direct_only_subset(self):
        result = small_run(self, runner, ["--runs", "onehot_12", "multi_12"], 2, teacher_runs=0)
        self.assertFalse(result["comparisons"])

    def test_all_nine_students_and_gain_direction(self):
        result = small_run(self, runner, [], 9)
        self.assertEqual(set(result["student_prompt_sha256"]), {"3", "6", "9", "12"})
        self.assertEqual(len(result["comparisons"]), 5)
        rows = {s["point"]: s for s in result["summary"]}
        for comparison in result["comparisons"]:
            kd, direct = rows[comparison["reference"]], rows[comparison["control"]]
            self.assertEqual(kd["depth"], direct["depth"])
            self.assertEqual(kd["mode"], "kd")
            self.assertAlmostEqual(comparison["last_unseen_mAP_gain_pp"],
                                   100 * (kd["last_unseen_mAP"] - direct["last_unseen_mAP"]))
