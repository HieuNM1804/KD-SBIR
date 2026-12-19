import os

# Required by deterministic CUDA matrix multiplication. It must be set before
# importing torch and before CUDA is initialized.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger

from src.dataset import TrainDataset, ValidDataset, WorkerInvariantSampler
from src.data_config import UNSEEN_CLASSES
from src.model import ZS_SBIR
from src.students import STUDENTS, student_key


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


def get_loaders(args):
    seed_everything(args.seed)
    
    train_dataset = TrainDataset(args)
    val_sketch = ValidDataset(args, mode='sketch')
    val_photo = ValidDataset(args)

    loader_kwargs = dict(
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
        worker_init_fn=seed_worker,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=WorkerInvariantSampler(train_dataset, args.seed),
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
        **loader_kwargs,
    )
    val_sketch_loader = DataLoader(
        dataset=val_sketch,
        batch_size=args.test_batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_kwargs,
    )
    val_photo_loader = DataLoader(
        dataset=val_photo,
        batch_size=args.test_batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 2),
        **loader_kwargs,
    )

    return train_loader, val_sketch_loader, val_photo_loader


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train one directly supervised CLIP or TinyCLIP student."
    )
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Dataset root containing sketch/ and photo/.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="",
        help="Initialize weights from a matching student checkpoint.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sketchy_2",
        choices=sorted(UNSEEN_CLASSES),
        help="Zero-shot split.",
    )
    parser.add_argument(
        "--student", "--backbone", choices=tuple(STUDENTS),
        type=student_key, default="openai_b32",
        help="Select one original student checkpoint.",
    )
    parser.add_argument(
        "--weights", help="Optional local .pt file or HF snapshot directory.",
    )
    parser.add_argument("--max_size", type=int, default=224)
    parser.add_argument(
        "--n_ctx_visual",
        type=int,
        default=3,
        help="Number of deep visual prompt tokens per modality.",
    )
    parser.add_argument(
        "--prompt_depth",
        type=int,
        default=12,
        help=(
            "Number of visual transformer layers receiving independent prompts."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Python, NumPy, PyTorch, and DataLoader workers.",
    )
    parser.add_argument("--lr", type=float, default=0.11)
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.95,
        help="SGD momentum for student optimization.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="SGD weight decay for student optimization.",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of DataLoader workers; sample RNG is worker-count invariant.",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        default=True,
        help="Show the tqdm training progress bar.",
    )
    parser.add_argument(
        "--no_progress",
        action="store_false",
        dest="progress",
        help="Disable the tqdm progress bar.",
    )
    parser.add_argument(
        "--lambda_domain",
        type=float,
        default=2.0,
        help="Weight for sketch-to-photo one-hot cross-entropy (paired photo only).",
    )
    parser.add_argument(
        "--kd_temperature",
        type=float,
        default=0.07,
        help="Temperature for the sketch-photo similarity distribution.",
    )
    parser.add_argument(
        "--lambda_modality",
        type=float,
        default=2.0,
        help=(
            "Shared weight for the sum of photo-text and sketch-text "
            "class cross-entropy losses."
        ),
    )
    parser.add_argument(
        "--image_text_kd_temperature",
        type=float,
        default=None,
        help="Override both image-text temperatures unless set separately.",
    )
    parser.add_argument(
        "--photo_text_kd_temperature",
        type=float,
        default=None,
        help="Photo-text temperature (default 0.15).",
    )
    parser.add_argument(
        "--sketch_text_kd_temperature",
        type=float,
        default=None,
        help="Sketch-text temperature (default 0.02).",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Run name, defaults to direct_<student>_<dataset>.",
    )

    args = parser.parse_args(argv)
    if not args.exp_name:
        args.exp_name = f"direct_{args.student}_{args.dataset}"
    shared = args.image_text_kd_temperature
    if args.photo_text_kd_temperature is None:
        args.photo_text_kd_temperature = 0.15 if shared is None else shared
    if args.sketch_text_kd_temperature is None:
        args.sketch_text_kd_temperature = 0.02 if shared is None else shared
    if args.max_size != 224:
        parser.error("All five checkpoints expect --max_size 224.")
    if args.n_ctx_visual < 1 or not 1 <= args.prompt_depth <= 12:
        parser.error("Use at least one prompt token and a depth from 1 to 12.")
    if args.batch_size < 2 or args.test_batch_size < 1 or args.epochs < 1 or args.workers < 0:
        parser.error("Need batch_size >= 2, positive epochs and test_batch_size, and workers >= 0.")
    if args.momentum < 0:
        parser.error("--momentum must be non-negative.")
    if args.weight_decay < 0:
        parser.error("--weight_decay must be non-negative.")
    if args.lambda_domain < 0:
        parser.error("--lambda_domain must be non-negative.")
    if args.lambda_modality < 0:
        parser.error("--lambda_modality must be non-negative.")
    if args.lambda_domain == 0 and args.lambda_modality == 0:
        parser.error("Enable at least one of --lambda_domain or --lambda_modality.")
    if args.kd_temperature <= 0:
        parser.error("--kd_temperature must be greater than 0.")
    if shared is not None and shared <= 0:
        parser.error("--image_text_kd_temperature must be greater than 0.")
    if args.photo_text_kd_temperature <= 0:
        parser.error("--photo_text_kd_temperature must be greater than 0.")
    if args.sketch_text_kd_temperature <= 0:
        parser.error("--sketch_text_kd_temperature must be greater than 0.")
    if args.ckpt_path and not os.path.isfile(args.ckpt_path):
        parser.error(f"Student checkpoint not found: {args.ckpt_path}")
    return args


def checkpoint_callbacks(directory):
    best = ModelCheckpoint(
        monitor="precision", dirpath=directory, filename="{epoch:02d}-{precision:.4f}",
        save_top_k=1, mode="max",
    )
    # A monitored callback may skip save_last on ties or regressions. Without
    # a monitor, Lightning keeps the latest epoch in best_model_path.
    last = ModelCheckpoint(
        monitor=None, dirpath=directory, filename="last",
        save_top_k=1, every_n_epochs=1, save_on_train_epoch_end=True,
    )
    return best, last


def run(args):
    print(f"[Direct supervised] student={args.student}, model={STUDENTS[args.student].name}, "
          f"dataset={args.dataset}, epochs={args.epochs}", flush=True)
    logger = TensorBoardLogger("tb_logs", name=args.exp_name)

    best_checkpoint, last_checkpoint = checkpoint_callbacks(f"saved_models/{args.exp_name}")
    train_loader, val_sketch_loader, val_photo_loader = get_loaders(args)
    if not len(train_loader):
        raise ValueError("No complete training batch. Check --root, --dataset and --batch_size.")
    if not len(val_sketch_loader) or not len(val_photo_loader):
        raise ValueError("Unseen sketches or photos missing. Check --root and --dataset.")
    callbacks = [best_checkpoint, last_checkpoint]
    if args.progress:
        callbacks.append(TQDMProgressBar(refresh_rate=20))

    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        min_epochs=1,
        max_epochs=args.epochs,
        benchmark=False,
        deterministic=True,
        logger=logger,
        check_val_every_n_epoch=1,
        enable_progress_bar=args.progress,
        callbacks=callbacks,
    )

    model = ZS_SBIR(args=args, classnames=train_loader.dataset.all_categories)
    if os.path.isfile(args.ckpt_path):
        print(f"Initializing student weights from {args.ckpt_path}")
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
        saved_student = ckpt.get("hyper_parameters", {}).get("student")
        if saved_student is not None and saved_student != args.student:
            raise ValueError(f"Checkpoint is for {saved_student}, requested {args.student}.")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        del ckpt

    trainer.fit(model, train_loader, [val_sketch_loader, val_photo_loader])
    history = model.retrieval_history
    if not history:
        raise RuntimeError("No retrieval scores recorded. Check the split and batch sizes.")
    best = max(history, key=lambda row: row["precision"])
    summary = dict(config=vars(args), history=history, best=best, last=history[-1])
    metrics_path = Path(last_checkpoint.best_model_path).with_suffix(".json")
    metrics_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    for tag, path in (("best", best_checkpoint.best_model_path),
                      ("last", last_checkpoint.best_model_path)):
        row = summary[tag]
        print(f"{args.student} {tag} epoch {row['epoch']} "
              f"mAP@{row['map_k']}={row['mAP']:.2%} "
              f"P@{row['p_k']}={row['precision']:.2%} ({path})")
    print(f"Retrieval summary: {metrics_path}")


if __name__ == "__main__":
    run(parse_args())
