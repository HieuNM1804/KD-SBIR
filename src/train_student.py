"""Train only the ViT-B/32 visual prompts on ground-truth retrieval and class labels."""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.dataset import TrainDataset, WorkerInvariantSampler
from src.retrieval import DATASET_ROOTS, evaluate, format_scores, validation_loaders
from src.student import PromptStudent, load_backbone, sample_negatives
from src.weights import STUDENTS


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(DATASET_ROOTS), default="sketchy_2")
    p.add_argument("--root", type=Path)
    p.add_argument("--weights", type=Path, help="Original ViT-B-32.pt for offline use")
    p.add_argument("--output-dir", type=Path, default=Path("student_results"))
    p.add_argument("--device", choices=["cuda", "cpu"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--test_batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n_ctx_visual", type=int, default=3)
    p.add_argument("--prompt_depth", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.11)
    p.add_argument("--momentum", type=float, default=0.95)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--lambda_domain", type=float, default=2.)
    p.add_argument("--lambda_modality", type=float, default=2.)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    args.max_size = 224
    args.root = str(args.root or DATASET_ROOTS[args.dataset])
    if args.batch_size < 2 or args.test_batch_size < 1 or args.workers < 0 or args.epochs < 1:
        p.error("Need batch_size >= 2, positive epochs and test_batch_size, and workers >= 0")
    if args.n_ctx_visual < 1 or not 1 <= args.prompt_depth <= 12:
        p.error("Need trainable tokens and prompt depth in [1, 12]")
    values = (args.lr, args.momentum, args.weight_decay, args.margin,
              args.lambda_domain, args.lambda_modality)
    if not all(math.isfinite(x) and x >= 0 for x in values) or args.lr == 0:
        p.error("Need positive learning rate and finite nonnegative hyperparameters")
    if args.lambda_domain == args.lambda_modality == 0:
        p.error("Enable at least one objective")
    return args


def train_epoch(model, loader, optimizer, rng, device, args):
    model.train()
    totals = dict(loss=0., triplet=0., sketch_ce=0., photo_ce=0.)
    steps = skipped = 0
    for photos, sketches, _, _, labels in tqdm(loader, desc="Train", leave=False):
        negatives = sample_negatives(labels, rng)
        if negatives is None:
            skipped += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        loss, terms = model(
            sketches.to(device, non_blocking=True), photos.to(device, non_blocking=True),
            labels.to(device), negatives.to(device), args.margin,
            args.lambda_domain, args.lambda_modality,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite student loss")
        loss.backward()
        optimizer.step()
        for key, term in dict(loss=loss, **terms).items():
            totals[key] += term.detach().item()
        steps += 1
    if not steps:
        raise RuntimeError("No usable training batches with a different-class negative")
    return dict(steps=steps, skipped_batches=skipped, **{k: v / steps for k, v in totals.items()})


def save_checkpoint(path, model, optimizer, scheduler, report, config, classnames):
    # Pretrained weights are immutable and identified by SHA-256.
    tmp = path.with_suffix(".tmp")
    torch.save(dict(prompts=model.prompts.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), metrics=report, config=config,
                    classes=classnames, backbone_sha256=STUDENTS["openai_b32"]["sha256"]), tmp)
    tmp.replace(path)


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    train = TrainDataset(args)
    if len(train.all_categories) < 2 or not all(train.all_photos_path.values()):
        raise ValueError("Expected at least two seen categories, each with positive photos")
    loader = DataLoader(train, batch_size=args.batch_size, num_workers=args.workers,
                        sampler=WorkerInvariantSampler(train, args.seed), drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")
    if not len(loader):
        raise ValueError("Fewer training sketches than batch_size")
    validation = validation_loaders(args.root, args.dataset, args.test_batch_size,
                                    args.workers, device)
    model = PromptStudent(load_backbone(args.weights, device), train.all_categories,
                          args.n_ctx_visual, args.prompt_depth, args.seed).to(device)
    optimizer = torch.optim.SGD(model.prompts.parameters(), lr=args.lr,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    rng = torch.Generator().manual_seed(args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  logit_scale_exp=model.backbone.logit_scale.exp().item())
    folder = args.output_dir / args.dataset / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(f"Output: {folder}\n{config}", flush=True)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        stats = train_epoch(model, loader, optimizer, rng, device, args)
        scheduler.step()
        model.eval()
        row = dict(epoch=epoch, **stats, **evaluate(model.encode, validation, args.dataset, device))
        history.append(row)
        improved = best is None or row["precision"] > best["precision"]
        if improved:
            best = row
            save_checkpoint(folder / "best.ckpt", model, optimizer, scheduler, row, config,
                            train.all_categories)
        save_checkpoint(folder / "last.ckpt", model, optimizer, scheduler, row, config,
                        train.all_categories)
        summary = dict(config=config, history=history, best=best, last=row)
        tmp = folder / "metrics.tmp"
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(folder / "metrics.json")
        print(f"Epoch {epoch}: {stats} {format_scores(row)}", flush=True)
    for tag in ("best", "last"):
        result = summary[tag]
        print(f"{tag} epoch {result['epoch']}: {format_scores(result)}")
    return folder


if __name__ == "__main__":
    run(parse_args())
