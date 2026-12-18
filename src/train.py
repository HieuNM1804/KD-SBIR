import os

# Required by deterministic CUDA matrix multiplication. It must be set before
# importing torch and before CUDA is initialized.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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
        help="Student checkpoint to resume.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sketchy_1",
        choices=sorted(UNSEEN_CLASSES),
        help="Zero-shot split.",
    )
    parser.add_argument("--backbone", type=str, default="ViT-B/32")
    parser.add_argument("--max_size", type=int, default=224)
    parser.add_argument(
        "--n_ctx_visual",
        type=int,
        default=4,
        help=(
            "Number of independent random deep visual-prompt tokens per "
            "modality; 0 disables visual prompts."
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
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="SGD momentum for student optimization.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-3,
        help="SGD weight decay for student optimization.",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test_batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=3)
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
        default=3.0,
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
        default=0.0,
        help=(
            "Shared weight for the sum of photo-text and sketch-text "
            "class cross-entropy losses."
        ),
    )
    parser.add_argument(
        "--image_text_kd_temperature",
        type=float,
        default=0.1,
        help="Shared fallback temperature for photo-text and sketch-text classification.",
    )
    parser.add_argument(
        "--photo_text_kd_temperature",
        type=float,
        default=None,
        help="Photo-text temperature, defaults to the shared temperature.",
    )
    parser.add_argument(
        "--sketch_text_kd_temperature",
        type=float,
        default=None,
        help="Sketch-text temperature, defaults to the shared temperature.",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default="teacher_visual_student_visual_only",
    )

    args = parser.parse_args()
    if args.photo_text_kd_temperature is None:
        args.photo_text_kd_temperature = args.image_text_kd_temperature
    if args.sketch_text_kd_temperature is None:
        args.sketch_text_kd_temperature = args.image_text_kd_temperature
    if args.n_ctx_visual < 0:
        parser.error("--n_ctx_visual must be greater than or equal to 0.")
    if args.prompt_depth < 1:
        parser.error("--prompt_depth must be greater than or equal to 1.")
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
    if args.image_text_kd_temperature <= 0:
        parser.error("--image_text_kd_temperature must be greater than 0.")
    if args.photo_text_kd_temperature <= 0:
        parser.error("--photo_text_kd_temperature must be greater than 0.")
    if args.sketch_text_kd_temperature <= 0:
        parser.error("--sketch_text_kd_temperature must be greater than 0.")
    logger = TensorBoardLogger("tb_logs", name=args.exp_name)

    checkpoint_callback = ModelCheckpoint(
        monitor="precision",
        dirpath=f"saved_models/{args.exp_name}",
        filename="{epoch:02d}-{precision:.4f}",
        save_top_k=1,
        mode="max",
        save_last=True,
    )

    train_loader, val_sketch_loader, val_photo_loader = get_loaders(args)
    progress_bar = TQDMProgressBar(refresh_rate=20)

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
        callbacks=[checkpoint_callback, progress_bar],
    )

    model = ZS_SBIR(args=args, classnames=train_loader.dataset.all_categories)
    if os.path.isfile(args.ckpt_path):
        print(f"Resuming training from {args.ckpt_path}")
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=False)

    trainer.fit(model, train_loader, [val_sketch_loader, val_photo_loader])
