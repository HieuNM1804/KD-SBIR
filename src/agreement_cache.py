"""Read-only compatibility with selectable-teacher bd6c988 cache format v6."""
import hashlib
import os
import pickle
from pathlib import Path

import torch

from src.teachers import TEACHERS


def _teacher_training_config(args):
    """Parameters that can change the prompt-tuned teacher targets."""
    spec = TEACHERS[args.teacher]
    return {
        "teacher_model": spec.model,
        "teacher_pretrained": spec.pretrained,
        "teacher_output_dim": spec.output_dim,
        "teacher_precision": "fp16",
        "teacher_n_ctx_visual": args.teacher_n_ctx_visual,
        "teacher_prompt_depth": args.teacher_prompt_depth,
        "teacher_prompt_std": args.teacher_prompt_std,
        "teacher_prompt_seed": args.teacher_prompt_seed,
        "teacher_prompt_gradient_checkpointing": (
            args.teacher_prompt_gradient_checkpointing
        ),
        "teacher_prompt_lr": args.teacher_prompt_lr,
        "teacher_momentum": args.teacher_momentum,
        "teacher_weight_decay": args.teacher_weight_decay,
        "pretrain_epochs": args.teacher_pretrain_epochs,
        "pretrain_batch_size": args.teacher_pretrain_batch_size,
        "lambda_retrieval": args.lambda_teacher_retrieval,
        "teacher_triplet_direction": "sketch_to_photo",
        "triplet_margin": args.teacher_triplet_margin,
        "scheduler": "StepLR",
        "scheduler_step_size": args.teacher_scheduler_step_size,
        "scheduler_gamma": args.teacher_scheduler_gamma,
        "checkpoint_selection": "best_unseen_precision",
        "seed": args.seed,
    }


def dataset_metadata(cfg, dataset):
    def fingerprint(paths):
        digest = hashlib.sha256()
        for path in paths:
            digest.update(os.path.relpath(path, cfg.root).replace("\\", "/").encode())
            digest.update(b"\0")
        return digest.hexdigest()

    return dict(
        format_version=6, dataset=cfg.dataset, max_size=dataset.max_size,
        classnames=list(dataset.all_categories),
        sketch_count=len(dataset.all_sketches_path), photo_count=len(dataset.all_photo_paths),
        sketch_fingerprint=fingerprint(dataset.all_sketches_path),
        photo_fingerprint=fingerprint(dataset.all_photo_paths),
    )


def _read(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc).lower():
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def matching_files(directory, expected):
    """Discover by validated metadata, even when users renamed a file."""
    directory = Path(directory)
    matches = {}
    if directory.exists() and not directory.is_dir():
        raise NotADirectoryError(directory)
    for path in sorted(directory.glob("*.pt")):
        try:
            payload = _read(path)
            metadata = payload.get("metadata", {})
            del payload
            if not isinstance(metadata, dict):
                raise ValueError("invalid cache metadata")
        except (OSError, RuntimeError, ValueError, EOFError, AttributeError, pickle.UnpicklingError) as exc:
            print(f"[Skip] {path.name} unreadable ({type(exc).__name__})", flush=True)
            continue
        for key, fields in expected.items():
            if any(metadata.get(k) != fields[k] for k in ("teacher_model", "teacher_pretrained")):
                continue
            mismatches = [k for k, v in fields.items() if metadata.get(k) != v]
            if mismatches:
                print(f"[Skip] {path.name} differs in {', '.join(mismatches)}", flush=True)
                continue
            if key in matches:
                raise ValueError(f"Two matching caches for {key}: {matches[key]} and {path}. "
                                 "Point --teacher_cache_dir to a folder with one match per teacher.")
            matches[key] = path
    return matches


def read_features(path, expected):
    payload = _read(path)
    if any(payload["metadata"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Cache changed during the run: {path}")
    if payload.get("teacher_best_epoch") not in (None, 1):
        raise ValueError(f"Expected a single training epoch in {path}")
    classes = len(expected["classnames"])
    features = {}
    for name, n in (("sketch_features", expected["sketch_count"]),
                    ("photo_features", expected["photo_count"]),
                    ("sketch_text", classes), ("photo_text", classes)):
        tensor = payload.get("teacher_" + name)
        if (not torch.is_tensor(tensor) or not tensor.is_floating_point()
                or tuple(tensor.shape) != (n, expected["teacher_output_dim"])):
            raise ValueError(f"Missing or incompatible {name} in {path}")
        features[name] = tensor
    return features
