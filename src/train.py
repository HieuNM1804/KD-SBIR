import os

# Required by deterministic CUDA matrix multiplication. It must be set before
# importing torch and before CUDA is initialized.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("USE_TF", "0")

import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import TQDMProgressBar

from src.dataset import TrainDataset, TeacherFeatureDataset, WorkerInvariantSampler
from src.teacher_retrieval import SeenReport
from src.data_config import UNSEEN_CLASSES
from src.model import ZS_SBIR
from src.teachers import TEACHERS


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
    if len(train_dataset.all_categories) < 2:
        raise ValueError("Expected at least two seen classes")
    if len(train_dataset) < max(args.teacher_pretrain_batch_size, args.batch_size):
        raise ValueError("Insufficient seen sketches for a full teacher and student batch")
    val_sketch = TeacherFeatureDataset(train_dataset.all_sketches_path, args.max_size)
    val_photo = TeacherFeatureDataset(train_dataset.all_photo_paths, args.max_size)

    loader_kwargs = dict(
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=1 if args.workers > 0 else None,
        worker_init_fn=seed_worker,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=WorkerInvariantSampler(train_dataset, args.seed),
        drop_last=True,  # RKD requires complete batches with at least two samples.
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


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Dataset root containing sketch/ and photo/.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sketchy_2",
        choices=sorted(UNSEEN_CLASSES),
        help="Use the seen classes of this split.",
    )
    parser.add_argument("--backbone", choices=["ViT-B/32"], default="ViT-B/32")
    parser.add_argument("--max_size", type=int, default=224)
    parser.add_argument(
        "--n_ctx_visual",
        type=int,
        default=3,
        help=(
            "Number of independent random deep visual-prompt tokens per "
            "modality."
        ),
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
    parser.add_argument("--epochs", type=int, default=5, help="Student KD epochs")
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
        "--teacher",
        choices=tuple(TEACHERS),
        default="dfn5b_h14",
        help="Select one teacher. The student backbone is set separately by --backbone.",
    )
    parser.add_argument(
        "--teacher_n_ctx_visual",
        type=int,
        default=9,
        help="Number of independent visual prompt tokens per teacher modality.",
    )
    parser.add_argument(
        "--teacher_prompt_depth",
        type=int,
        default=12,
        help="Number of initial teacher visual blocks receiving prompts; -1 uses all.",
    )
    parser.add_argument(
        "--teacher_prompt_std",
        type=float,
        default=0.02,
        help="Standard deviation for teacher visual prompt initialization.",
    )
    parser.add_argument(
        "--teacher_prompt_lr",
        type=float,
        default=0.03,
        help="SGD learning rate for teacher prompt pretraining.",
    )
    parser.add_argument(
        "--teacher_prompt_seed",
        type=int,
        default=42,
        help="Teacher-prompt initialization seed (default: 42).",
    )
    parser.add_argument(
        "--teacher_prompt_gradient_checkpointing",
        action="store_true",
        default=True,
        help="Recompute teacher forwards during backward to reduce memory.",
    )
    parser.add_argument(
        "--no_teacher_prompt_gradient_checkpointing",
        action="store_false",
        dest="teacher_prompt_gradient_checkpointing",
        help="Disable teacher prompt gradient checkpointing.",
    )
    parser.add_argument(
        "--teacher_momentum",
        type=float,
        default=0.9,
        help="SGD momentum for teacher prompt pretraining.",
    )
    parser.add_argument(
        "--teacher_weight_decay",
        "--weight_decay_teacher",
        dest="teacher_weight_decay",
        type=float,
        default=1e-3,
        help="SGD weight decay for teacher prompt pretraining.",
    )
    parser.add_argument(
        "--teacher_pretrain_epochs", type=int, default=1,
        help="Number of teacher epochs. The adaptation sweep requires one.",
    )
    parser.add_argument(
        "--teacher_pretrain_batch_size",
        type=int,
        default=64,
        help="Image batch size used during teacher prompt pretraining.",
    )
    parser.add_argument(
        "--lambda_teacher_retrieval",
        type=float,
        default=1.5,
        help="Weight for the teacher prompt retrieval loss.",
    )
    parser.add_argument("--teacher_triplet_margin", type=float, default=0.3)
    parser.add_argument(
        "--lambda_domain",
        type=float,
        default=2.0,
        help="Weight for sketch-photo domain distillation.",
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
            "modality distillation losses."
        ),
    )
    parser.add_argument(
        "--image_text_kd_temperature",
        type=float,
        default=0.1,
        help="Shared fallback temperature for photo-text and sketch-text KD.",
    )
    parser.add_argument(
        "--photo_text_kd_temperature",
        type=float,
        default=0.15,
        help="Photo-text KD temperature (default: 0.15).",
    )
    parser.add_argument(
        "--sketch_text_kd_temperature",
        type=float,
        default=0.02,
        help="Sketch-text KD temperature (default: 0.02).",
    )
    parser.add_argument("--output_dir", default="seen_metrics")
    parser.add_argument("--exp_name", default="")
    parser.add_argument("--retrieval_chunk_size", type=int, default=64,
                        help="Sketch rows ranked simultaneously against all seen photos")

    return parser


def parse_args(argv=None, *, parser=None):
    parser = parser or build_parser()
    args = parser.parse_args(argv)
    if args.teacher_prompt_seed is None:
        args.teacher_prompt_seed = args.seed
    if args.photo_text_kd_temperature is None:
        args.photo_text_kd_temperature = args.image_text_kd_temperature
    if args.sketch_text_kd_temperature is None:
        args.sketch_text_kd_temperature = args.image_text_kd_temperature
    if args.n_ctx_visual < 1:
        parser.error("--n_ctx_visual must be positive")
    if args.workers < 0 or min(args.epochs, args.test_batch_size, args.retrieval_chunk_size) < 1:
        parser.error("Invalid workers, epochs, evaluation batch size or retrieval chunk size")
    if args.batch_size < 2 or args.lr <= 0:
        parser.error("Student batch size must be >=2 and LR must be positive")
    if args.lambda_teacher_retrieval <= 0 or args.teacher_triplet_margin < 0:
        parser.error("Teacher retrieval weight must be positive and margin non-negative")
    if args.lambda_domain == args.lambda_modality == 0:
        parser.error("Enable at least one distillation loss")
    if args.prompt_depth < 1:
        parser.error("--prompt_depth must be greater than or equal to 1.")
    if args.momentum < 0:
        parser.error("--momentum must be non-negative.")
    if args.weight_decay < 0:
        parser.error("--weight_decay must be non-negative.")
    if args.teacher_n_ctx_visual < 1:
        parser.error(
            "--teacher_n_ctx_visual must be at least 1 when teacher prompts train."
        )
    if args.teacher_prompt_depth == 0 or args.teacher_prompt_depth < -1:
        parser.error("--teacher_prompt_depth must be -1 or greater than 0.")
    if args.teacher_prompt_std <= 0:
        parser.error("--teacher_prompt_std must be greater than 0.")
    if args.teacher_prompt_lr <= 0:
        parser.error("--teacher_prompt_lr must be greater than 0.")
    if args.teacher_momentum < 0:
        parser.error("--teacher_momentum must be non-negative.")
    if args.teacher_weight_decay < 0:
        parser.error("--teacher_weight_decay must be non-negative.")
    if args.teacher_pretrain_epochs < 1:
        parser.error("--teacher_pretrain_epochs must be at least 1.")
    if args.teacher_pretrain_batch_size < 2:
        parser.error("--teacher_pretrain_batch_size must be at least 2.")
    if args.lambda_domain < 0:
        parser.error("--lambda_domain must be non-negative.")
    if args.lambda_modality < 0:
        parser.error("--lambda_modality must be non-negative.")
    if args.image_text_kd_temperature <= 0:
        parser.error("--image_text_kd_temperature must be greater than 0.")
    if args.photo_text_kd_temperature <= 0:
        parser.error("--photo_text_kd_temperature must be greater than 0.")
    if args.sketch_text_kd_temperature <= 0:
        parser.error("--sketch_text_kd_temperature must be greater than 0.")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime for teacher pretraining and distillation")
    train, sketches, photos = get_loaders(args)
    data = train.dataset
    report = SeenReport(args, data)
    print(f"[Seen] {args.dataset} | {len(data.all_categories)} classes | "
          f"{len(data)} sketches | {len(data.all_photo_paths)} photos", flush=True)
    print(f"[Run] teacher={args.teacher}, epochs={args.teacher_pretrain_epochs}, "
          f"validation=last | student={args.backbone}, epochs={args.epochs}, validation=every epoch",
          flush=True)
    trainer = Trainer(
        accelerator="gpu", devices=1, max_epochs=args.epochs,
        benchmark=False, deterministic=True, logger=False, enable_checkpointing=False,
        check_val_every_n_epoch=1, num_sanity_val_steps=0,
        enable_progress_bar=args.progress, enable_model_summary=False,
        callbacks=[TQDMProgressBar(refresh_rate=20)] if args.progress else [],
    )
    model = ZS_SBIR(args, data.all_categories, report)
    model.prepare_teacher(data)
    print("[Student] Starting distillation with in-memory teacher features", flush=True)
    trainer.fit(model, train, [sketches, photos])
    print(f"Results saved in {report.directory}", flush=True)


if __name__ == "__main__":
    main()
