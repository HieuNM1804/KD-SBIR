"""Frozen teacher loading and visual prompt optimization for one epoch."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.dataset import TeacherFeatureDataset, WorkerInvariantSampler
from src.teacher_prompts import build_teacher_prompt_controller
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


def train_teacher_epoch(cfg, teacher, prompts, train_dataset, workers, show_progress):
    """Train prompt banks for exactly one complete sampler pass."""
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

    retrieval_total = 0.0
    steps = 0
    skipped = 0
    batches = tqdm(
        loader,
        desc="Teacher prompt pretrain 1/1",
        disable=not show_progress,
    )
    with torch.enable_grad():
        for photo, sketch, _, _, labels in batches:
            if labels.min() == labels.max():
                # No valid negative. The loss would be a detached zero.
                skipped += 1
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
            if show_progress:
                batches.set_postfix(
                    T_TRI=f"{retrieval.item():.3f}",
                )
    if steps == 0:
        raise RuntimeError(
            "Teacher pretraining requires a full batch containing at least two classes."
        )
    print(
        f"[Teacher Pretrain] epoch=1, "
        f"retrieval={retrieval_total / steps:.6f}"
    )
    return dict(epoch=1, steps=steps, skipped_single_class=skipped,
                retrieval_loss=retrieval_total / steps)


def build_prompts(args, teacher):
    controller = build_teacher_prompt_controller(
        teacher=teacher,
        n_ctx=args.teacher_n_ctx_visual,
        depth=args.teacher_prompt_depth,
        std=args.teacher_prompt_std,
        seed=args.teacher_prompt_seed,
    )
    print(
        "[Teacher Prompt] initialized for teacher pretraining "
        f"(n_ctx_visual={args.teacher_n_ctx_visual}, "
        f"depth={controller.depth}, std={args.teacher_prompt_std}, "
        f"trainable_params={controller.trainable_parameter_count():,})"
    )
    return controller


@torch.no_grad()
def encode_images(cfg, teacher, prompts, paths, modality):
    teacher_parameter = teacher.visual.conv1.weight
    teacher_device = teacher_parameter.device
    teacher_dtype = teacher_parameter.dtype
    dataset = TeacherFeatureDataset(paths, cfg.max_size)
    loader = DataLoader(
        dataset,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        pin_memory=teacher_device.type == "cuda",
        persistent_workers=False,
        prefetch_factor=1 if cfg.workers > 0 else None,
    )
    output = torch.empty(
        len(paths),
        teacher.visual.output_dim,
        dtype=torch.float16,
    )
    offset = 0
    batches = tqdm(
        loader,
        desc=f"Teacher seen {modality}",
        disable=not cfg.progress,
    )
    for images in batches:
        images = images.to(
            teacher_device, dtype=teacher_dtype, non_blocking=True
        )
        features = prompts(images, modality)
        end = offset + len(features)
        output[offset:end].copy_(features.to(dtype=torch.float16).cpu())
        offset = end
    return output


@torch.no_grad()
def encode_classes(teacher, classnames):
    sketch_texts = [
        f"a sketch of a {name.replace('_', ' ')}."
        for name in classnames
    ]
    photo_texts = [
        f"a photo of a {name.replace('_', ' ')}."
        for name in classnames
    ]
    teacher_device = next(teacher.parameters()).device
    tokens = teacher.text_tokenizer(
        sketch_texts + photo_texts
    ).to(teacher_device)
    text_features = F.normalize(teacher.encode_text(tokens).float(), dim=-1)
    class_count = len(classnames)
    return text_features[:class_count], text_features[class_count:]
