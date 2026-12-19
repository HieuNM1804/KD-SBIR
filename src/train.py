import os

# Required by deterministic CUDA matrix multiplication. It must be set before
# importing torch and before CUDA is initialized.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.io import TorchCheckpointIO

from src.dataset import (
    CrossDatasetValidDataset,
    TrainDataset,
    ValidDataset,
    WorkerInvariantSampler,
)
from src.data_config import CROSS_DATASET_CLASSES, UNSEEN_CLASSES
from src.model import ZS_SBIR, default_teacher_cache_path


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


def _read_target_classes(path):
    with open(path, "r", encoding="utf-8") as file:
        classes = [line.strip() for line in file if line.strip()]
    if len(classes) != len(set(classes)):
        raise ValueError("--target_classes_file contains duplicate categories.")
    return classes


def get_loaders(args):
    seed_everything(args.seed)
    
    train_dataset = TrainDataset(args)
    source_val_sketch = ValidDataset(args, mode="sketch")
    source_val_photo = ValidDataset(args, mode="photo")

    protocol_key = (args.dataset, args.target_dataset)
    if args.target_classes_file:
        target_classes = _read_target_classes(args.target_classes_file)
    else:
        if protocol_key not in CROSS_DATASET_CLASSES:
            supported = ", ".join(
                f"{source}->{target}"
                for source, target in sorted(CROSS_DATASET_CLASSES)
            )
            raise ValueError(
                f"No built-in cross-dataset subset for "
                f"{args.dataset}->{args.target_dataset}. "
                f"Supported paper protocols: {supported}. Use "
                "--target_classes_file for a custom direction."
            )
        target_classes = list(CROSS_DATASET_CLASSES[protocol_key])

    target_val_sketch = CrossDatasetValidDataset(
        args.target_root,
        target_classes,
        args.max_size,
        mode="sketch",
    )
    target_val_photo = CrossDatasetValidDataset(
        args.target_root,
        target_classes,
        args.max_size,
        mode="photo",
    )
    print(
        f"[Cross-Dataset] source={args.dataset}, "
        f"target={args.target_dataset}, classes={len(target_classes)}, "
        f"queries={len(target_val_sketch):,}, "
        f"gallery={len(target_val_photo):,}"
    )
    print("[Cross-Dataset Classes] " + ", ".join(target_classes))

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
    source_val_sketch_loader = DataLoader(
        dataset=source_val_sketch,
        batch_size=args.test_batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_kwargs,
    )
    source_val_photo_loader = DataLoader(
        dataset=source_val_photo,
        batch_size=args.test_batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 2),
        **loader_kwargs,
    )

    target_val_sketch_loader = DataLoader(
        dataset=target_val_sketch,
        batch_size=args.test_batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 3),
        **loader_kwargs,
    )
    target_val_photo_loader = DataLoader(
        dataset=target_val_photo,
        batch_size=args.test_batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 4),
        **loader_kwargs,
    )

    return (
        train_loader,
        source_val_sketch_loader,
        source_val_photo_loader,
        target_val_sketch_loader,
        target_val_photo_loader,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train on source, evaluate once on target.")
    parser.add_argument(
        "--mode", choices=("onehot", "kd"), default="onehot",
        help="onehot uses paired photos and class labels (default). kd uses DFN5B.",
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
        help="Student checkpoint to resume.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sketchy_1",
        choices=sorted(UNSEEN_CLASSES),
        help="Zero-shot split.",
    )
    parser.add_argument(
        "--target_root",
        type=str,
        required=True,
        help="Target dataset root containing sketch/ and photo/.",
    )
    parser.add_argument(
        "--target_dataset",
        type=str,
        required=True,
        choices=sorted(UNSEEN_CLASSES),
        help="Target dataset/split used only for cross-dataset evaluation.",
    )
    parser.add_argument(
        "--target_classes_file",
        type=str,
        default="",
        help=(
            "Optional custom target subset, one category directory name per "
            "line. Without it, the fixed ZSE-SBIR/SpLIP S->T(21) or S->Q(11) "
            "subset from src.data_config is used."
        ),
    )
    parser.add_argument("--backbone", type=str, default="ViT-B/32")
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
    parser.add_argument("--test_batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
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
        "--teacher_pretrain_epochs",
        type=int,
        default=1,
        help=(
            "Pretrain teacher visual prompts for this many epochs, freeze them, "
            "materialize tuned features before student training. Set 0 to "
            "use the original frozen DFN5B teacher."
        ),
    )
    parser.add_argument(
        "--teacher_pretrain_batch_size",
        type=int,
        default=64,
        help="Image batch size used during teacher prompt pretraining.",
    )
    parser.add_argument(
        "--teacher_scheduler_step_size",
        type=int,
        default=5,
        help="StepLR step size for teacher prompt pretraining.",
    )
    parser.add_argument(
        "--teacher_scheduler_gamma",
        type=float,
        default=0.1,
        help="StepLR decay factor for teacher prompt pretraining.",
    )
    parser.add_argument(
        "--teacher_cache_path",
        type=str,
        default="",
        help=(
            "Optional .pt file for persistent prompt-tuned teacher features and "
            "text targets. Existing compatible files skip DFN5B entirely."
        ),
    )
    parser.add_argument(
        "--teacher_cache_dir",
        type=str,
        default="",
        help=(
            "Directory for automatically named teacher caches. Defaults to "
            "/kaggle/working/teacher_cache on Kaggle and teacher_cache elsewhere."
        ),
    )
    parser.add_argument(
        "--rebuild_teacher_cache",
        action="store_true",
        help="Ignore and overwrite an existing persistent teacher cache.",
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
        help="Weight for sketch-to-photo CE or KD.",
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
            "CE or KD losses."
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
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
    )

    args = parser.parse_args(argv)
    if not args.exp_name:
        args.exp_name = f"across_{args.mode}_{args.dataset}_to_{args.target_dataset}"
    if os.path.abspath(args.root) == os.path.abspath(args.target_root):
        parser.error("--root and --target_root must identify different datasets.")
    if args.dataset == args.target_dataset:
        parser.error("--dataset and --target_dataset must be different.")
    if args.target_classes_file and not os.path.isfile(args.target_classes_file):
        parser.error("--target_classes_file does not exist.")
    if args.teacher_prompt_seed is None:
        args.teacher_prompt_seed = args.seed
    if args.photo_text_kd_temperature is None:
        args.photo_text_kd_temperature = args.image_text_kd_temperature
    if args.sketch_text_kd_temperature is None:
        args.sketch_text_kd_temperature = args.image_text_kd_temperature
    if args.n_ctx_visual < 1:
        parser.error("--n_ctx_visual must be positive to train the visual prompts.")
    if args.batch_size < 2 or args.test_batch_size < 1 or args.epochs < 1 or args.workers < 0:
        parser.error("Need batch_size >= 2, positive test_batch_size and epochs, and workers >= 0.")
    if args.kd_temperature <= 0:
        parser.error("--kd_temperature must be greater than 0.")
    if args.lambda_domain == 0 and args.lambda_modality == 0:
        parser.error("Enable at least one objective.")
    if args.prompt_depth < 1:
        parser.error("--prompt_depth must be greater than or equal to 1.")
    if args.momentum < 0:
        parser.error("--momentum must be non-negative.")
    if args.weight_decay < 0:
        parser.error("--weight_decay must be non-negative.")
    if args.mode == "onehot":
        # Older KD command lines can be reused without consulting teacher caches.
        args.teacher_pretrain_epochs = 0
        args.teacher_cache_path = ""
        args.teacher_cache_dir = ""
        args.rebuild_teacher_cache = False
    else:
        if args.teacher_n_ctx_visual < 1 and args.teacher_pretrain_epochs > 0:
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
        if args.teacher_pretrain_epochs < 0:
            parser.error("--teacher_pretrain_epochs must be non-negative.")
        if args.teacher_pretrain_batch_size < 2:
            parser.error("--teacher_pretrain_batch_size must be at least 2.")
        if args.teacher_scheduler_step_size < 1:
            parser.error("--teacher_scheduler_step_size must be at least 1.")
        if args.teacher_scheduler_gamma <= 0:
            parser.error("--teacher_scheduler_gamma must be greater than 0.")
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


def configure_teacher_cache(args, train_dataset):
    if not args.teacher_cache_path and args.teacher_pretrain_epochs > 0:
        args.teacher_cache_path = default_teacher_cache_path(
            args,
            train_dataset,
        )
        print(f"[Teacher Cache] automatic path: {args.teacher_cache_path}")

    cache_exists = bool(args.teacher_cache_path) and os.path.isfile(
        args.teacher_cache_path
    )
    if (
        args.teacher_cache_path
        and (args.rebuild_teacher_cache or not cache_exists)
        and args.teacher_pretrain_epochs == 0
    ):
        raise ValueError(
            "Creating a persistent teacher cache requires "
            "--teacher_pretrain_epochs greater than 0."
        )
    if args.rebuild_teacher_cache and not args.teacher_cache_path:
        raise ValueError(
            "--rebuild_teacher_cache requires --teacher_cache_path or "
            "--teacher_pretrain_epochs greater than 0."
        )


class LocalCheckpointIO(TorchCheckpointIO):
    """Write full CLIP checkpoints without an extra in-memory copy."""

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            torch.save(checkpoint, temp)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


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
    print(f"[Across] mode={args.mode}, student={args.backbone}, epochs={args.epochs}", flush=True)
    logger = TensorBoardLogger("tb_logs", name=args.exp_name)
    best, last = checkpoint_callbacks(f"saved_models/{args.exp_name}")
    (
        train_loader,
        source_val_sketch_loader,
        source_val_photo_loader,
        target_val_sketch_loader,
        target_val_photo_loader,
    ) = get_loaders(args)
    if not len(train_loader):
        raise ValueError("No complete source batches. Check --root and --batch_size.")
    if not len(source_val_sketch_loader) or not len(source_val_photo_loader):
        raise ValueError("Source validation requires both unseen sketches and photos.")
    if args.mode == "kd":
        configure_teacher_cache(args, train_loader.dataset)

    callbacks = [best, last]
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
        plugins=[LocalCheckpointIO()],
    )

    model = ZS_SBIR(args=args, classnames=train_loader.dataset.all_categories)
    if os.path.isfile(args.ckpt_path):
        print(f"Resuming training from {args.ckpt_path}")
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=False)

    if args.mode == "kd":
        model.cache_teacher_features(
            train_loader.dataset,
            source_val_sketch_loader,
            source_val_photo_loader,
            batch_size=args.teacher_pretrain_batch_size,
            workers=args.workers,
            show_progress=args.progress,
        )

    # Source validation controls teacher and student checkpoint selection.
    # Target images never participate in training or model selection.
    trainer.fit(
        model,
        train_loader,
        [source_val_sketch_loader, source_val_photo_loader],
    )

    # Evaluate the source winner exactly once. Target P@100 is never used to
    # rank epochs, even when the target has its own in-domain cutoff.
    if not best.best_model_path:
        raise RuntimeError("No student checkpoint selected on the source split.")
    checkpoint = torch.load(
        best.best_model_path, map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    source_epoch = checkpoint["epoch"] + 1
    del checkpoint
    print(f"[Across] source checkpoint (epoch {source_epoch}): {best.best_model_path}")
    model.evaluating_target = True
    trainer.validate(
        model,
        dataloaders=[target_val_sketch_loader, target_val_photo_loader],
        verbose=False,
    )
    # Lightning returns one entry per loader. These are joint retrieval scores.
    scores = trainer.callback_metrics
    report = {
        "mode": args.mode,
        "student": args.backbone,
        "source": args.dataset,
        "target": args.target_dataset,
        "target_classes": target_val_sketch_loader.dataset.classes,
        "source_best_epoch": source_epoch,
        "source_best_precision": best.best_model_score.item(),
        "source_best_checkpoint": best.best_model_path,
        "source_last_checkpoint": last.best_model_path,
        "target_mAP@all": scores["mAP"].item(),
        "target_P@100": scores["precision"].item(),
    }
    output = Path(best.best_model_path).with_suffix(".target.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[Across] results: {output}")
    return report


if __name__ == "__main__":
    run(parse_args())
