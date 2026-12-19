"""Pairwise KD target agreement on one shared epoch of seen training batches."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("USE_TF", "0")

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from src.agreement_cache import dataset_metadata, matching_files, read_features, _teacher_training_config
from src.agreement_metrics import compare
from src.agreement_report import save, heatmaps, jsd_summary
from src.data_config import UNSEEN_CLASSES
from src.dataset import TrainDataset, WorkerInvariantSampler
from src.teacher_training import build_prompts, encode_classes, encode_images, load_backbone, train_teacher_epoch
from src.teachers import TEACHERS


TABLE7 = ["openai_l14", "metaclip_l14", "dfn2b_l14", "laion_h14", "dfn5b_h14"]
BRANCHES = ("sketch_photo", "photo_text", "sketch_text")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Folder containing sketch/ and photo/")
    parser.add_argument("--dataset", choices=tuple(UNSEEN_CLASSES), default="sketchy_2")
    parser.add_argument("--teachers", choices=tuple(TEACHERS), nargs="+", default=TABLE7)
    parser.add_argument("--teacher_cache_dir", default="/content/teacher_cache" if Path("/content").is_dir()
                        else "teacher_cache", help="Read-only folder of selectable-teacher .pt caches")
    parser.add_argument("--cache_only", action="store_true", help="Fail before training if a cache is missing")
    parser.add_argument("--output_dir", default="teacher_agreement")
    parser.add_argument("--batch_size", type=int, default=64, help="KD candidate count")
    parser.add_argument("--top_k", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--shuffled_jsd", action="store_true",
                        help="Also compute the exact expected JSD under uniform negative shuffling "
                             "per query, keeping every same-class probability fixed")
    parser.add_argument("--kd_temperature", type=float, default=0.07)
    parser.add_argument("--photo_text_kd_temperature", type=float, default=0.15)
    parser.add_argument("--sketch_text_kd_temperature", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_pretrain_batch_size", type=int, default=64)
    parser.add_argument("--teacher_n_ctx_visual", type=int, default=9)
    parser.add_argument("--teacher_prompt_depth", type=int, default=12)
    parser.add_argument("--teacher_prompt_std", type=float, default=0.02)
    parser.add_argument("--teacher_prompt_lr", type=float, default=0.03)
    parser.add_argument("--teacher_prompt_seed", type=int, default=42)
    parser.add_argument("--teacher_momentum", type=float, default=0.9)
    parser.add_argument("--teacher_weight_decay", type=float, default=0.001)
    parser.add_argument("--lambda_teacher_retrieval", type=float, default=1.5)
    parser.add_argument("--teacher_triplet_margin", type=float, default=0.3)
    parser.add_argument("--no_teacher_prompt_gradient_checkpointing", dest="teacher_prompt_gradient_checkpointing",
                        action="store_false")
    parser.add_argument("--test_batch_size", type=int, default=128, help="Feature extraction only")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no_progress", action="store_false", dest="progress")
    parser.set_defaults(max_size=224, teacher_pretrain_epochs=1,
                        teacher_scheduler_step_size=5, teacher_scheduler_gamma=0.1)
    cfg = parser.parse_args(argv)
    if len(cfg.teachers) < 2 or len(set(cfg.teachers)) != len(cfg.teachers):
        parser.error("Select at least two distinct teachers without repetitions")
    if min(cfg.batch_size, cfg.teacher_pretrain_batch_size) < 2 or cfg.test_batch_size < 1 or cfg.workers < 0:
        parser.error("Invalid batch size or workers")
    if min(cfg.top_k) < 1 or max(cfg.top_k) > cfg.batch_size or len(cfg.top_k) != len(set(cfg.top_k)):
        parser.error("Top-K values must be distinct and within the KD batch size")
    if cfg.teacher_n_ctx_visual < 1 or cfg.teacher_prompt_depth not in range(1, 13):
        parser.error("Use at least one teacher token and a shared prompt depth in [1, 12]")
    for key in ("kd_temperature", "photo_text_kd_temperature", "sketch_text_kd_temperature",
                "teacher_prompt_lr", "teacher_prompt_std", "lambda_teacher_retrieval"):
        if not math.isfinite(getattr(cfg, key)) or getattr(cfg, key) <= 0:
            parser.error(f"--{key} must be positive and finite")
    for key in ("teacher_momentum", "teacher_weight_decay", "teacher_triplet_margin"):
        if not math.isfinite(getattr(cfg, key)) or getattr(cfg, key) < 0:
            parser.error(f"--{key} must be nonnegative and finite")
    return cfg


def batch_plan(data, batch_size, seed):
    """Use exactly the sampler and paired photos from student epoch zero."""
    sampler = WorkerInvariantSampler(data, seed)
    n = len(data) // batch_size * batch_size
    if n == 0:
        raise ValueError("No full KD batches")
    indices = [(i, data.paired_photo_index(epoch, i)) for epoch, i in sampler]
    return torch.tensor(indices[:n], dtype=torch.long).reshape(-1, batch_size, 2)


def positive_masks(data, plan):
    """Match the original KD candidate order, including repeated photo slots."""
    def labels(paths, indices):
        ids = [data.category_to_label[os.path.basename(os.path.dirname(path))] for path in paths]
        return torch.tensor(ids, dtype=torch.long)[indices]

    sketch = labels(data.all_sketches_path, plan[:, :, 0])
    photo = labels(data.all_photo_paths, plan[:, :, 1])
    if not torch.equal(sketch, photo):
        raise ValueError("Sketch and paired photo labels disagree in the KD plan")
    same_class = sketch.unsqueeze(2) == photo.unsqueeze(1)
    text = sketch.reshape(-1, 1) == torch.arange(len(data.all_categories))
    return dict(sketch_photo=same_class.flatten(0, 1), sketch_text=text, photo_text=text)


def train_features(cfg, data, device):
    import open_clip
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    teacher = load_backbone(cfg.teacher, device)
    teacher.text_tokenizer = open_clip.get_tokenizer(TEACHERS[cfg.teacher].model)
    prompts = build_prompts(cfg, teacher)
    stats = train_teacher_epoch(cfg, teacher, prompts, data, cfg.workers, cfg.progress)
    prompts.eval().requires_grad_(False)
    sk_text, ph_text = encode_classes(teacher, data.all_categories)
    return dict(
        sketch_text=sk_text.cpu(), photo_text=ph_text.cpu(),
        sketch_features=encode_images(cfg, teacher, prompts, data.all_sketches_path, "sketch"),
        photo_features=encode_images(cfg, teacher, prompts, data.all_photo_paths, "photo"),
    ), stats


@torch.inference_mode()
def kd_logits(cfg, features, plan, device):
    """One FP32 logit matrix per branch. Preserve repeated photo slots and batch order."""
    def unit(tensor):
        x = tensor.to(device=device, dtype=torch.float32)
        if not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
            raise ValueError("Invalid teacher features (zero or nonfinite vector)")
        return F.normalize(x, dim=-1)

    sk_text = unit(features["sketch_text"])
    ph_text = unit(features["photo_text"])
    n_batches, batch, _ = plan.shape
    scores = {name: torch.empty((n_batches * batch, width), dtype=torch.float32)
              for name, width in zip(BRANCHES, (batch, len(ph_text), len(sk_text)))}
    for start in range(0, n_batches, 32):
        draw = plan[start:start + 32]
        rows = slice(start * batch, (start + len(draw)) * batch)
        sk = unit(features["sketch_features"][draw[:, :, 0]])
        ph = unit(features["photo_features"][draw[:, :, 1]])
        # Each bmm block is a separate KD minibatch, never a merged gallery.
        sp = torch.bmm(sk, ph.transpose(1, 2)) / cfg.kd_temperature
        scores["sketch_photo"][rows].copy_(sp.flatten(0, 1))
        scores["photo_text"][rows].copy_(ph.flatten(0, 1) @ ph_text.T / cfg.photo_text_kd_temperature)
        scores["sketch_text"][rows].copy_(sk.flatten(0, 1) @ sk_text.T / cfg.sketch_text_kd_temperature)
    return scores


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    data = TrainDataset(args)
    if len(data.all_categories) < max(2, max(args.top_k)):
        raise ValueError("Too few seen classes for the requested top-K values")
    plan = batch_plan(data, args.batch_size, args.seed)
    masks = positive_masks(data, plan) if args.shuffled_jsd else {}
    common = dataset_metadata(args, data)
    configs = {key: argparse.Namespace(**vars(args), teacher=key) for key in args.teachers}
    expected = {key: {**common, **_teacher_training_config(cfg)} for key, cfg in configs.items()}
    paths = matching_files(args.teacher_cache_dir, expected)
    missing = [key for key in configs if key not in paths]
    rows = len(plan) * args.batch_size
    print(f"[Seen] {args.dataset} | {len(data.all_categories)} classes | {len(plan)} batches | "
          f"{rows:,} aligned rows per branch | {device}", flush=True)
    print(f"[Candidates] sketch_photo={args.batch_size} | photo_text=sketch_text={len(data.all_categories)} "
          f"| K={args.top_k} | seed={args.seed}", flush=True)
    for key in configs:
        print(f"[{key}] {paths.get(key, 'no compatible cache')}", flush=True)
    if missing and (args.cache_only or device.type != "cuda"):
        raise RuntimeError(f"Missing matching caches for {missing}. Supply them or enable GPU training "
                           "without --cache_only.")
    if missing and len(data) < args.teacher_pretrain_batch_size:
        raise ValueError("No full teacher pretraining batch")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = Path(args.output_dir) / f"{args.dataset}_{stamp}"
    out.mkdir(parents=True)
    print(f"Output {out.resolve()}", flush=True)
    plan_info = dict(sampler_epoch=0, batches=len(plan), rows=rows, dropped_sketches=len(data)-rows,
                     distinct_photos=plan[:, :, 1].unique().numel(),
                     sha256=hashlib.sha256(plan.numpy().astype("<i8").tobytes()).hexdigest())
    report = dict(complete=False, config=vars(args), data=common, plan=plan_info,
                  conventions=dict(jsd="base 2 divergence, no square root",
                                   spearman="average ranks, undefined rows excluded",
                                   top_k="slot overlap / K, earlier position wins ties"),
                  hardware=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                  torch_version=str(torch.__version__), teachers={}, comparisons=[])
    if args.shuffled_jsd:
        report["conventions"].update(
            jsd_shuffled_bits="Exact expectation over uniform permutations of one teacher's "
                              "negative slots per row. All same-class slots stay fixed.",
            jsd_delta_bits="Expected shuffled JSD minus original JSD, in bits.",
        )
    banks = {branch: {} for branch in BRANCHES}
    save(out, report)
    try:
        for key, cfg in configs.items():
            info = dict(settings=_teacher_training_config(cfg))
            if key in paths:
                features = read_features(paths[key], expected[key])
                info.update(source="cache", path=str(paths[key].resolve()))
            else:
                print(f"[{key}] Training teacher prompts for one epoch", flush=True)
                features, stats = train_features(cfg, data, device)
                info.update(source="trained_in_memory", training=stats)
            logits = kd_logits(cfg, features, plan, device)
            for branch in BRANCHES:
                banks[branch][key] = logits[branch]
            del features, logits
            report["teachers"][key] = info
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Emit each pair as soon as its second teacher becomes available.
            previous = list(report["teachers"])[:-1]
            for branch in BRANCHES:
                for other in previous:
                    pair = {name: banks[branch][name] for name in (other, key)}
                    result, = compare(pair, branch, args.top_k, device, positive_mask=masks.get(branch))
                    report["comparisons"].append(result)
                    print(f"{branch} | {other} vs {key} | " + " | ".join(
                        f"{name}={value:.5f}" if value is not None else f"{name}=NA"
                        for name, value in result.items()
                        if name == "spearman" or name.startswith(("jsd_", "top_"))), flush=True)
            save(out, report)
        if args.shuffled_jsd:
            report["jsd_summary"] = jsd_summary(report["comparisons"], BRANCHES)
            for row in report["jsd_summary"]:
                print(f"[JSD bits] {row['branch']} | pairs={row['pairs']} | "
                      f"original={row['jsd_bits']:.6f} | shuffled={row['jsd_shuffled_bits']:.6f} | "
                      f"delta={row['jsd_delta_bits']:+.6f}", flush=True)
        heatmaps(out, report, BRANCHES)
        report["complete"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save(out, report)
    print(f"Done. {len(report['comparisons'])} pair/branch results in {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
