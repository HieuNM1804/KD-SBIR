"""Compare one-hot, multi-positive and KD training at matched student prompt depths."""
from src.train import build_parser
from src.controls import compare_students, control_args

import torch
from torch.nn import functional as F


def conditions():
    plan = {}
    for depth in (3, 6, 9, 12):
        modes = ["onehot", "kd"]
        if depth == 12:
            modes.append("multi")
        for mode in modes:
            name = f"{mode}_{depth}"
            plan[name] = dict(point=name, mode=mode, use_teacher=mode == "kd", depth=depth,
                              reference=None if mode == "kd" else f"kd_{depth}")
    return plan


def arguments(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir="depth_supervision")
    names = list(conditions())
    parser.add_argument("--runs", choices=names, nargs="+", default=names,
                        help="Run all comparisons or any subset using explicit method_depth names.")
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1,
                        help="Use two GPUs for independent direct-supervision runs")
    parser.add_argument("--image_cache_dir", help="Local directory for resized uint8 images")
    parser.add_argument("--cache_workers", type=int, default=16, help="Parallel image cache builders")
    parser.add_argument("--skip_seen_eval", action="store_true",
                        help="Evaluate only unseen classes after each direct-supervision epoch")
    args = control_args(parser, argv)
    if args.cache_workers < 1:
        parser.error("--cache_workers must be positive")
    if args.gpus == 2 and len(args.runs) < 2:
        parser.error("Supply at least two student runs or use --gpus 1")
    if (args.gpus == 2 or args.skip_seen_eval or args.image_cache_dir) and any(
            conditions()[name]["use_teacher"] for name in args.runs):
        parser.error("The fast path is for direct supervision. Pass --runs onehot_3 onehot_6 onehot_9 onehot_12")
    if len(set(args.runs)) != len(args.runs):
        parser.error("Repeated run")
    if args.prompt_depth != 12:
        parser.error("Use --runs to choose depths, e.g. --runs onehot_3 kd_3")
    return args


def logits(a, b, temperature):
    return F.normalize(a.float(), dim=-1) @ F.normalize(b.float(), dim=-1).T / temperature


def make_objective(args, spec, device):
    mode = spec["mode"]
    if mode == "kd":
        return None  # Original two-direction KL, identical to the adaptation sweep.
    if mode not in ("onehot", "multi"):
        raise ValueError(mode)

    def direct(cfg, features, labels):
        photos, sketches, _, _, active, sketch_text, photo_text, _, _ = features
        if active:
            raise ValueError("Direct supervision expects the teacher to be disabled")
        scores = logits(sketches, photos, cfg.kd_temperature)
        if mode == "onehot":
            # Only the same-position photo is positive, even if labels repeat.
            domain = F.cross_entropy(scores, torch.arange(len(labels), device=labels.device))
        else:
            same = labels[:, None] == labels[None, :]
            domain = -((scores.log_softmax(1) * same).sum(1) / same.sum(1)).mean()
        photo = logits(photos, photo_text, cfg.photo_text_kd_temperature)
        sketch = logits(sketches, sketch_text, cfg.sketch_text_kd_temperature)
        return domain, F.cross_entropy(photo, labels) + F.cross_entropy(sketch, labels)

    return direct


def run(args, device):
    plan = {key: spec for key, spec in conditions().items() if key in args.runs}
    return compare_students(args, plan, make_objective, device)


if __name__ == "__main__":
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime")
    if torch.cuda.device_count() < args.gpus:
        raise RuntimeError("Select two GPUs in Kaggle or use --gpus 1")
    run(args, torch.device("cuda"))
