"""Frozen teacher loading and visual prompt optimization for final-epoch distillation."""
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.dataset import WorkerInvariantSampler
from src.losses import batch_hard_teacher_triplet_loss
from src.teachers import TEACHERS


def load_backbone(key, device):
    import open_clip
    from clip import clip

    spec = TEACHERS[key]
    print(
        f"[Teacher] Loading {spec.model} ({spec.pretrained}) in FP16, "
        f"output_dim={spec.output_dim}"
    )
    if key == "openai_b32":
        # Use the same verified OpenAI checkpoint file as the default student.
        # OpenCLIP builds an independent model compatible with teacher prompts.
        teacher = open_clip.load_openai_model(
            clip.download_model("ViT-B/32"), precision="fp16", device=device
        )
    else:
        cfg = open_clip.get_pretrained_cfg(spec.model, spec.pretrained)
        if not cfg:
            raise ValueError(f"Missing OpenCLIP pretrained config for {key}")
        teacher = open_clip.create_model(
            spec.model,
            pretrained=spec.pretrained,
            force_quick_gelu=bool(cfg.get("quick_gelu", False)),
            precision="fp16",
            device=device,
        )
    if teacher.visual.output_dim != spec.output_dim:
        raise ValueError(
            f"{key} has output_dim={teacher.visual.output_dim}, "
            f"expected {spec.output_dim}."
        )
    teacher.eval().requires_grad_(False)
    return teacher


def train_teacher_prompts(cfg, teacher, prompts, train_dataset, workers, show_progress,
                          *, on_batch_end=None):
    """Keep optimizer, scaler and sampler state across all teacher epochs."""
    def encode(images, modality):
        if cfg.teacher_prompt_gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(lambda x: prompts(x, modality), images, use_reentrant=False)
        return prompts(images, modality)

    teacher_parameter = teacher.visual.conv1.weight
    teacher_device = teacher_parameter.device
    teacher_dtype = teacher_parameter.dtype
    prompts.requires_grad_(True)
    loader = DataLoader(
        train_dataset,
        batch_size=cfg.teacher_pretrain_batch_size,
        shuffle=False,
        sampler=WorkerInvariantSampler(train_dataset, cfg.seed),
        drop_last=True,
        num_workers=workers,
        pin_memory=teacher_device.type == "cuda",
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    optimizer = torch.optim.SGD(
        prompts.parameters(),
        lr=cfg.teacher_prompt_lr,
        momentum=cfg.teacher_momentum,
        weight_decay=cfg.teacher_weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=teacher_device.type == "cuda",
    )

    # Adaptation progress counts minibatches. GradScaler may skip an SGD
    # update on overflow, so report actual optimizer steps separately.
    updates = 0
    if on_batch_end is not None:
        def count_update(*_):
            nonlocal updates
            updates += 1
        optimizer.register_step_post_hook(count_update)

    history = []
    for epoch in range(1, cfg.teacher_pretrain_epochs + 1):
        retrieval_total = 0.0
        steps = 0
        skipped = 0
        batches = tqdm(
            loader,
            desc=f"Teacher prompt pretrain {epoch}/{cfg.teacher_pretrain_epochs}",
            disable=not show_progress,
        )
        with torch.enable_grad():
            for index, (photo, sketch, _, _, labels) in enumerate(batches, 1):
                if labels.min() == labels.max():
                    # No valid negative. The loss would be a detached zero.
                    skipped += 1
                    if on_batch_end is not None:
                        on_batch_end(index, updates, skipped)
                    continue
                photo = photo.to(
                    teacher_device, dtype=teacher_dtype, non_blocking=True
                )
                sketch = sketch.to(
                    teacher_device, dtype=teacher_dtype, non_blocking=True
                )
                labels = labels.to(teacher_device, non_blocking=True)
                with torch.amp.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=teacher_device.type == "cuda",
                ):
                    photo_features = encode(photo, "photo")
                    sketch_features = encode(sketch, "sketch")
                    retrieval = batch_hard_teacher_triplet_loss(
                        sketch_features,
                        photo_features,
                        labels,
                        cfg.teacher_triplet_margin,
                    )
                    loss = cfg.lambda_teacher_retrieval * retrieval
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                retrieval_total += retrieval.detach().item()
                steps += 1
                if on_batch_end is not None:
                    on_batch_end(index, updates, skipped)
                if show_progress:
                    batches.set_postfix(
                        T_TRI=f"{retrieval.item():.3f}",
                    )
        if steps == 0:
            raise RuntimeError(
                "Teacher pretraining requires a full batch containing at least two classes."
            )
        mean_loss = retrieval_total / steps
        print(f"[Teacher Pretrain] epoch={epoch}, retrieval={mean_loss:.6f}", flush=True)
        history.append(dict(epoch=epoch, steps=steps, skipped_single_class=skipped,
                            retrieval_loss=mean_loss))

    return dict(**history[-1], history=history, total_steps=sum(item["steps"] for item in history))
