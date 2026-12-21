"""Matched student experiments using the adaptation sweep's training and evaluation."""
from src.adaptation_sweep import (
    Evaluation, capture, fit_student, make_plan, parse_args, seed_everything,
)
from src.dataset import TrainDataset
from src.model import _build_teacher_prompts, _load_teacher, encode_teacher_text
from src.sweep_report import SweepReport, write_csv
from src.image_cache import attach_cache

import copy
import math
import torch


def control_args(parser, argv):
    args = parse_args(argv, parser=parser)
    if args.teacher_pretrain_epochs != 1:
        parser.error("The controls use one adaptation epoch")
    if args.max_size != 224 or args.prompt_depth > 12:
        parser.error("ViT-B/32 needs 224px images and at most 12 prompted layers")
    if min(args.lambda_domain, args.lambda_modality, args.kd_temperature) <= 0:
        parser.error("These comparisons require both CD and CM and a positive temperature")
    if not all(math.isfinite(x) for x in vars(args).values() if isinstance(x, float)):
        parser.error("Expected finite hyperparameters")
    return args


class ComparisonReport(SweepReport):
    def __init__(self, args, plan, evaluation, device):
        super().__init__(args, plan, evaluation, device)
        self.initialization = {}
        self.metadata.update(teacher_scores=None, comparisons=[])

    def check_initialization(self, digest, depth):
        if self.initialization.setdefault(str(depth), digest) != digest:
            raise RuntimeError(f"Student initialization changed at depth {depth}")

    def save(self, complete):
        # Independent GPU workers can finish in any order.
        order = {point: i for i, point in enumerate(self.plan)}
        self.summary.sort(key=lambda row: order[row["point"]])
        self.history.sort(key=lambda row: (order[row["point"]], row["epoch"]))
        completed = {row["point"]: row for row in self.summary}
        comparisons = []
        for row in self.summary:
            ref = completed.get(row["reference"])
            if ref is None:
                continue
            delta = dict(reference=ref["point"], control=row["point"], depth=row["depth"])
            for label, prefix in (("best", "student"), ("last", "last")):
                for split in ("seen", "unseen"):
                    for metric in ("mAP", "precision"):
                        key = f"{prefix}_{split}_{metric}"
                        delta[f"{label}_{split}_{metric}_gain_pp"] = 100 * (ref[key] - row[key])
            comparisons.append(delta)
        self.metadata["comparisons"] = comparisons
        if comparisons:
            write_csv(self.directory / "comparisons.csv", comparisons)
        super().save(complete)

    def finish(self):
        if [s["point"] for s in self.summary] != list(self.plan):
            raise RuntimeError("Some student runs are incomplete")
        plot_comparison(self.summary, self.args.dataset, self.directory / "comparison.png")
        self.save(complete=True)
        print(f"[Complete] {self.archive.resolve()}", flush=True)


def plot_comparison(rows, dataset, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = ("seen", "unseen") if "student_seen_mAP" in rows[0] else ("unseen",)
    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), max(3.8, len(rows) * .6)),
                             layout="constrained", squeeze=False)
    fig.suptitle(f"{dataset}   /   Student mAP@{rows[0]['map_at']} (%)")
    for ax, split in zip(axes[0], splits):
        for i, row in enumerate(rows):
            best = row[f"student_{split}_mAP"] * 100
            last = row[f"last_{split}_mAP"] * 100
            ax.plot([best, last], [i, i], color="#9AABB5", lw=2)
            ax.scatter(last, i, s=85, marker="s", facecolors="none", edgecolors="#BC571D",
                       label="Last" if i == 0 else None, zorder=3)
            ax.scatter(best, i, s=32, c="#17537C", label="Selected by unseen P@K" if i == 0 else None, zorder=4)
        ax.set_yticks(range(len(rows)), [row["point"] for row in rows])
        ax.set_ylim(len(rows) - .5, -.5)
        ax.set_title(split.capitalize())
        ax.grid(axis="x", alpha=.25)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def prepare_teacher(args, data, evaluation, report, device):
    teacher = _load_teacher(args)
    prompts = _build_teacher_prompts(args, teacher)
    plan = make_plan(["100"], len(data) // args.teacher_pretrain_batch_size)
    _, stats = capture(args, teacher, prompts, data, plan)
    report.training = {**stats, **plan["100"]}
    text = encode_teacher_text(teacher, data.all_categories)
    dtype = teacher.visual.conv1.weight.dtype
    scores, bank = evaluation.measure(lambda x, mode: prompts(x.to(dtype=dtype), mode),
                                      device, "Teacher 100%", teacher=True)
    report.metadata["teacher_scores"] = scores
    return text, bank


def compare_students(args, plan, make_objective, device):
    """One adapted teacher, fresh student and sampler for every requested condition."""
    seed_everything(args.seed)
    data = TrainDataset(args)
    if len(data.all_categories) < 2 or len(data) < args.batch_size:
        raise ValueError("Need at least two seen classes and one full student batch")
    evaluation = Evaluation(args, data)
    report = ComparisonReport(args, plan, evaluation, device)
    if args.skip_seen_eval:
        print("[Evaluation] Unseen only. All seen training pairs remain eligible.", flush=True)
    if args.image_cache_dir:
        attach_cache(args, data, evaluation)
    if args.gpus == 2:
        from src.parallel_direct import run_parallel
        run_parallel(args, plan, data, evaluation, report)
        report.finish()
        return report
    if any(r["use_teacher"] for r in plan.values()):
        text, bank = prepare_teacher(args, data, evaluation, report, device)
        # Keep the original dataset free of teacher tensors for direct supervision.
        kd_data = copy.copy(data)
        kd_data.set_teacher_features(bank["sketch"], bank["photo"])
    for index, (name, spec) in enumerate(plan.items(), 1):
        print(f"[Run {index}/{len(plan)}] {name} | depth={spec['depth']}", flush=True)
        cfg = copy.copy(args)
        cfg.prompt_depth = spec["depth"]
        use_teacher = spec["use_teacher"]
        fit_student(cfg, name, kd_data if use_teacher else data, text if use_teacher else None,
                    evaluation, report, device, objective=make_objective(cfg, spec, device),
                    use_teacher=use_teacher)
    report.finish()
    return report
