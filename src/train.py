import os

# Required by deterministic CUDA matrix multiplication. It must be set before
# importing torch and before CUDA is initialized.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.dataset import TrainDataset, RetrievalDataset, WorkerInvariantSampler, image_paths
from src.data_config import UNSEEN_CLASSES
from src.losses import distill, loss_fn
from src.model import CustomCLIP, _load_clip_model
from src.retrieval import Report, retrieval_metrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % 2**32
    torch.manual_seed(worker_seed)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loader(args, data, training=False):
    return DataLoader(
        data, batch_size=args.batch_size if training else args.test_batch_size,
        sampler=WorkerInvariantSampler(data, args.seed) if training else None,
        drop_last=training, num_workers=args.workers, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=1 if args.workers else None,
        persistent_workers=training and args.workers > 0,
    )


def evaluation_loaders(args, train):
    unseen = UNSEEN_CLASSES[args.dataset]
    splits = {}
    for split, classes in (("seen", train.all_categories), ("unseen", unseen)):
        splits[split] = {}
        for mode in ("sketch", "photo"):
            if split == "seen":
                paths = train.all_sketches_path if mode == "sketch" else train.all_photo_paths
            else:
                paths = [path for name in classes for path in image_paths(args.root, mode, name)]
            splits[split][mode] = loader(args, RetrievalDataset(paths, classes, args.max_size))
        print(f"[{split}] {len(classes)} classes | "
              f"{len(splits[split]['sketch'].dataset):,} sketches | "
              f"{len(splits[split]['photo'].dataset):,} photos", flush=True)
    return splits


@torch.no_grad()
def evaluate(args, model, loaders, device, stage, epoch, split):
    model.eval()
    bank = {}
    for mode, batches in loaders.items():
        features = []
        for images in tqdm(batches, desc=f"{stage} {split} {mode}", disable=not args.progress):
            features.append(model.encode_image(images.to(device, non_blocking=True), mode).cpu())
        bank[mode] = torch.cat(features)
    scores = retrieval_metrics(
        bank["sketch"], bank["photo"].to(device),
        loaders["sketch"].dataset.labels, loaders["photo"].dataset.labels,
        args.dataset, args.retrieval_chunk_size, args.progress,
    )
    print(f"[{stage.capitalize()} {split}] epoch={epoch} | "
          f"mAP@{scores['map_at']}={scores['mAP']:.6f} | "
          f"P@{scores['p_at']}={scores['precision']:.6f}", flush=True)
    return scores, bank


def train_epoch(args, model, batches, optimizer, device, stage, epoch, targets):
    model.train()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    bar = tqdm(batches, desc=f"{stage.capitalize()} epoch {epoch}", disable=not args.progress)
    for step, (photos, sketches, labels, photo_ids, sketch_ids) in enumerate(bar, 1):
        optimizer.zero_grad(set_to_none=True)
        features = model((photos.to(device, non_blocking=True),
                          sketches.to(device, non_blocking=True), labels))
        if stage == "teacher":
            loss, parts = loss_fn(args, features)
        else:
            # Gather by actual sampler indices. A photo may appear in multiple slots.
            loss, parts = distill(args, features, targets["photo"][photo_ids].to(device),
                                  targets["sketch"][sketch_ids].to(device))
        loss.backward()
        optimizer.step()
        totals += torch.stack([loss, *parts.values()]).detach()
        if args.progress and step % 20 == 0:
            bar.set_postfix(loss=f"{totals[0].item() / step:.4f}")
    averages = (totals / len(batches)).tolist()
    if not np.isfinite(averages).all():
        raise FloatingPointError(f"Nonfinite {stage} training loss at epoch {epoch}")
    print(f"[{stage.capitalize()} train] epoch={epoch} | steps={len(batches)} | "
          f"loss={averages[0]:.6f} | CD={averages[1]:.6f} | CM={averages[2]:.6f}", flush=True)
    return dict(steps=len(batches), lr=optimizer.param_groups[0]["lr"],
                loss=averages[0], cd_loss=averages[1], cm_loss=averages[2])


def fit_stage(args, stage, train, validation, report, device, targets=None):
    # Restart the sampler, prompts, optimizer and schedule for each stage.
    seed_everything(args.seed)
    model = CustomCLIP(args, _load_clip_model(args.backbone), train.all_categories).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    batches = loader(args, train, training=True)
    objective = "one-hot CE" if stage == "teacher" else "symmetric KL"
    print(f"[{stage.capitalize()}] OpenAI {args.backbone} | {objective} | "
          f"trainable={sum(p.numel() for p in params):,} | "
          f"SGD lr={args.lr} momentum={args.momentum}", flush=True)
    best_bank = None
    for epoch in range(1, args.epochs + 1):
        stats = train_epoch(args, model, batches, optimizer, device, stage, epoch, targets)
        scheduler.step()
        seen, bank = evaluate(args, model, validation["seen"], device, stage, epoch, "seen")
        unseen, unseen_bank = evaluate(args, model, validation["unseen"], device, stage, epoch, "unseen")
        improved = report.record(stage, epoch, stats, seen, unseen)
        if stage == "teacher" and improved:
            # Keep only the matching seen features. Unseen examples never enter KD.
            best_bank = bank
        del bank, unseen_bank
    return best_bank


def run(args, device):
    train = TrainDataset(args)
    if len(train.all_categories) < 2 or len(train) < args.batch_size:
        raise ValueError("Need at least two seen classes and one full training batch")
    validation = evaluation_loaders(args, train)
    report = Report(args, train.all_categories, UNSEEN_CLASSES[args.dataset], validation)
    targets = fit_stage(args, "teacher", train, validation, report, device)
    best = report.best["teacher"]
    print(f"[Teacher selected] epoch={best['epoch']} | unseen "
          f"P@{best['p_at']}={best['precision']:.6f} | using seen features for KD", flush=True)
    fit_stage(args, "student", train, validation, report, device, targets)
    print(f"Results saved in {report.directory.resolve()}", flush=True)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="One-hot CLIP teacher followed by same-size self-distillation")
    parser.add_argument("--root", required=True)
    parser.add_argument("--dataset", choices=sorted(UNSEEN_CLASSES), default="sketchy_2")
    parser.add_argument("--backbone", choices=["ViT-B/32"], default="ViT-B/32")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per stage, shared by both models")
    parser.add_argument("--n_ctx_visual", type=int, default=3)
    parser.add_argument("--prompt_depth", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retrieval_chunk_size", type=int, default=64)
    parser.add_argument("--lambda_domain", type=float, default=2.)
    parser.add_argument("--lambda_modality", type=float, default=2.)
    parser.add_argument("--kd_temperature", type=float, default=0.07)
    parser.add_argument("--photo_text_kd_temperature", type=float, default=0.15)
    parser.add_argument("--sketch_text_kd_temperature", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="self_kd_results")
    parser.add_argument("--exp_name", default="")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--no_progress", action="store_false", dest="progress")
    parser.set_defaults(progress=True, max_size=224)
    args = parser.parse_args(argv)
    if args.n_ctx_visual < 1 or not 1 <= args.prompt_depth <= 12:
        parser.error("Use positive prompt length and depth 1 to 12")
    if args.workers < 0 or args.batch_size < 2 or min(args.epochs, args.test_batch_size,
                                                    args.retrieval_chunk_size) < 1:
        parser.error("Invalid number of workers, epochs or batch size")
    if not all(np.isfinite(v) for v in vars(args).values() if isinstance(v, float)):
        parser.error("Expected finite hyperparameters")
    if min(args.lr, args.kd_temperature, args.photo_text_kd_temperature, args.sketch_text_kd_temperature) <= 0:
        parser.error("Learning rate and temperatures must be positive")
    if min(args.momentum, args.weight_decay, args.lambda_domain, args.lambda_modality) < 0:
        parser.error("Momentum, decay and loss weights must be nonnegative")
    if args.lambda_domain == args.lambda_modality == 0:
        parser.error("Enable at least one objective")
    return args


if __name__ == "__main__":
    options = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime for CLIP ViT-B/32 training")
    run(options, torch.device("cuda"))
