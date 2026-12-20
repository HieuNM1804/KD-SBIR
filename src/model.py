import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F
import open_clip
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from clip import clip
from clip.model import build_model
from src.dataset import TeacherFeatureDataset
from src.losses import loss_fn
from src.teacher_prompts import build_teacher_prompt_controller
from src.teachers import TEACHERS
from src.teacher_training import load_backbone, train_teacher_prompts

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _image_text_kd_active(args):
    return args.lambda_modality > 0


def _load_clip_model(backbone):
    model_path = clip.download_model(backbone)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = model.state_dict()
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)

    return build_model(state_dict)


def _build_teacher_prompts(args, teacher):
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


def _load_teacher(args):
    spec = TEACHERS[args.teacher]
    teacher = load_backbone(args.teacher, device)
    if _image_text_kd_active(args):
        teacher.text_tokenizer = open_clip.get_tokenizer(spec.model)
    return teacher


@torch.no_grad()
def encode_teacher_text(teacher, classnames):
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


def freeze_clip(clip_model):
    clip_model.requires_grad_(False)


def _random_parameter(rows, width, seed):
    if rows == 0:
        return None
    generator = torch.Generator(device="cpu").manual_seed(seed)
    parameter = torch.empty(rows, width)
    nn.init.normal_(parameter, std=0.02, generator=generator)
    return nn.Parameter(parameter)


class IndependentVisualPromptLearner(nn.Module):
    def __init__(
        self,
        n_ctx_visual,
        visual_width,
        seed,
        prompt_depth,
    ):
        super().__init__()
        self.ctx = _random_parameter(n_ctx_visual, visual_width, seed)
        self.compound_prompts = nn.ParameterList(
            [
                _random_parameter(
                    n_ctx_visual,
                    visual_width,
                    seed + layer_index,
                )
                for layer_index in range(1, prompt_depth)
                if n_ctx_visual > 0
            ]
        )

    def forward(self):
        return self.ctx, list(self.compound_prompts)


class CustomCLIP(nn.Module):
    def __init__(
        self,
        cfg,
        clip_model,
        classnames,
        teacher,
        teacher_text=None,
        use_teacher=True,
    ):
        super().__init__()
        self.cfg = cfg
        freeze_clip(clip_model)
        self.clip_model = clip_model
        self.dtype = clip_model.dtype

        visual_width = clip_model.visual.ln_pre.normalized_shape[0]
        prompt_depth = min(
            cfg.prompt_depth,
            clip_model.visual.transformer.layers,
        )
        self.classnames = tuple(classnames)
        self.image_text_kd_active = _image_text_kd_active(cfg)
        self.photo_text_active = self.image_text_kd_active
        self.sketch_text_active = self.image_text_kd_active
        self.photo_visual_prompt = IndependentVisualPromptLearner(
            cfg.n_ctx_visual,
            visual_width,
            cfg.seed + 201,
            prompt_depth,
        )
        self.sketch_visual_prompt = IndependentVisualPromptLearner(
            cfg.n_ctx_visual,
            visual_width,
            cfg.seed + 202,
            prompt_depth,
        )
        photo_texts = [
            f"a photo of a {name.replace('_', ' ')}."
            for name in self.classnames
        ]
        sketch_texts = [
            f"a sketch of a {name.replace('_', ' ')}."
            for name in self.classnames
        ]
        self.register_buffer(
            "_student_photo_tokens",
            clip.tokenize(photo_texts),
            persistent=False,
        )
        self.register_buffer(
            "_student_sketch_tokens",
            clip.tokenize(sketch_texts),
            persistent=False,
        )
        self.register_buffer(
            "_student_photo_text_features",
            None,
            persistent=False,
        )
        self.register_buffer(
            "_student_sketch_text_features",
            None,
            persistent=False,
        )

        # Keep the frozen teacher outside the student optimizer.
        object.__setattr__(self, "_teacher", teacher)
        self.teacher_active = use_teacher
        self.teacher_prompts = _build_teacher_prompts(cfg, teacher) if teacher is not None else None
        if use_teacher and teacher is None and self.image_text_kd_active and teacher_text is None:
            raise ValueError("Precomputed KD requires teacher text features")
        if not use_teacher and (teacher is not None or teacher_text is not None):
            raise ValueError("Direct supervision takes no teacher inputs")

        sketch_text, photo_text = teacher_text or (None, None)
        self.register_buffer("_teacher_sketch_text", sketch_text, persistent=False)
        self.register_buffer("_teacher_photo_text", photo_text, persistent=False)

        print(
            "[Student] frozen text encoder with fixed modality templates; "
            "independent deep visual prompts; "
            f"n_ctx_visual={cfg.n_ctx_visual}, "
            f"prompt_depth={prompt_depth}"
        )
        print(
            f"[Domain {'KD' if use_teacher else 'CE'}] sketch-photo branch -> "
            f"active={cfg.lambda_domain > 0}, lambda={cfg.lambda_domain}, "
            f"temperature={cfg.kd_temperature}"
        )
        print(
            f"[Modality {'KD' if use_teacher else 'CE'}] photo-text + sketch-text -> "
            f"lambda={cfg.lambda_modality}, "
            f"photo_temperature={cfg.photo_text_kd_temperature}, "
            f"sketch_temperature={cfg.sketch_text_kd_temperature}"
        )

    @torch.no_grad()
    def _materialize_teacher_features(
        self,
        paths,
        modality,
        batch_size,
        workers,
        show_progress,
    ):
        teacher_parameter = self._teacher.visual.conv1.weight
        teacher_device = teacher_parameter.device
        teacher_dtype = teacher_parameter.dtype
        dataset = TeacherFeatureDataset(paths, self.cfg.max_size)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=1 if workers > 0 else None,
        )
        output = torch.empty(
            len(paths),
            self._teacher.visual.output_dim,
            dtype=torch.float16,
        )
        offset = 0
        batches = tqdm(
            loader,
            desc=f"Teacher seen {modality}",
            disable=not show_progress,
        )
        for images in batches:
            images = images.to(
                teacher_device, dtype=teacher_dtype, non_blocking=True
            )
            features = self.teacher_prompts(images, modality)
            end = offset + len(features)
            output[offset:end].copy_(features.to(dtype=torch.float16).cpu())
            offset = end
        return output

    def prepare_teacher(self, train_dataset):
        """Encode all seen images with the final teacher for both evaluation and KD."""
        cfg = self.cfg
        stats = train_teacher_prompts(
            cfg, self._teacher, self.teacher_prompts, train_dataset, cfg.workers, cfg.progress
        )
        self.teacher_prompts.eval().requires_grad_(False)
        if self.image_text_kd_active:
            self.get_teacher_text_features()
        sketches = self._materialize_teacher_features(
            train_dataset.all_sketches_path, "sketch", cfg.test_batch_size, cfg.workers, cfg.progress
        )
        photos = self._materialize_teacher_features(
            train_dataset.all_photo_paths, "photo", cfg.test_batch_size, cfg.workers, cfg.progress
        )
        train_dataset.set_teacher_features(sketches, photos)
        self.teacher_prompts = None
        object.__setattr__(self, "_teacher", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return stats

    def train(self, mode=True):
        super().train(mode)
        self.clip_model.eval()
        if self._teacher is not None:
            self._teacher.eval()
        return self

    def get_teacher_text_features(self):
        if self._teacher_sketch_text is not None:
            return self._teacher_sketch_text, self._teacher_photo_text

        self._teacher_sketch_text, self._teacher_photo_text = encode_teacher_text(
            self._teacher, self.classnames
        )
        return (
            self._teacher_sketch_text,
            self._teacher_photo_text,
        )

    def get_visual_prompt(self, modality):
        if modality == "photo":
            return self.photo_visual_prompt()
        return self.sketch_visual_prompt()

    def get_student_text_features(self, modality):
        feature_name = f"_student_{modality}_text_features"
        features = getattr(self, feature_name)
        if features is None:
            tokens = getattr(self, f"_student_{modality}_tokens")
            with torch.no_grad():
                features = F.normalize(
                    self.clip_model.encode_text(tokens).float(),
                    dim=-1,
                )
            setattr(self, feature_name, features)
        return features

    def encode_student_image(self, image, modality):
        visual_prompt, compound_prompts = self.get_visual_prompt(modality)
        features = self.clip_model.visual(
            image.type(self.dtype),
            visual_prompt,
            compound_prompts,
        )
        return features / features.norm(dim=-1, keepdim=True)

    def forward(self, x):
        (
            photo_tensor,
            sk_tensor,
            teacher_photo_base,
            teacher_sketch_base,
            _label,
        ) = x
        photo_features = self.encode_student_image(photo_tensor, "photo")
        sketch_features = self.encode_student_image(sk_tensor, "sketch")
        student_photo_text = (
            F.normalize(self.get_student_text_features("photo"), dim=-1)
            if self.photo_text_active
            else None
        )
        student_sketch_text = (
            F.normalize(self.get_student_text_features("sketch"), dim=-1)
            if self.sketch_text_active
            else None
        )
        teacher_photo_features = photo_features.detach()
        teacher_sketch_features = sketch_features.detach()
        teacher_sketch_text = None
        teacher_photo_text = None
        if self.teacher_active:
            teacher_photo_features = teacher_photo_base
            teacher_sketch_features = teacher_sketch_base
            if self.image_text_kd_active:
                teacher_sketch_text, teacher_photo_text = (
                    self.get_teacher_text_features()
                )

        return (
            photo_features,
            sketch_features,
            teacher_photo_features,
            teacher_sketch_features,
            self.teacher_active,
            student_sketch_text,
            student_photo_text,
            teacher_sketch_text,
            teacher_photo_text,
        )

    def extract_feature(self, image, modality):
        return self.encode_student_image(image, modality)


class ZS_SBIR(pl.LightningModule):
    def __init__(self, args, classnames, report):
        super().__init__()
        self.args = args
        clip_model = _load_clip_model(args.backbone)

        self.report = report

        teacher = _load_teacher(args)
        self.model = CustomCLIP(
            cfg=args,
            clip_model=clip_model,
            classnames=classnames,
            teacher=teacher,
        )

        self.val_step_outputs_sk = []
        self.val_step_outputs_ph = []

    def prepare_teacher(self, data):
        teacher_device = self.model._teacher.visual.conv1.weight.device
        stats = self.model.prepare_teacher(data)
        self.report.record(
            "teacher", stats["epoch"], data.teacher_sketch_features, data.teacher_photo_features,
            teacher_device, training=stats,
        )

    def configure_optimizers(self):
        student_params = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        param_groups = [
            {
                "params": student_params,
                "lr": self.args.lr,
                "momentum": self.args.momentum,
                "weight_decay": self.args.weight_decay,
            }
        ]
        optimizer = torch.optim.SGD(
            params=param_groups,
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
            momentum=self.args.momentum,
        )
        trainable = sum(
            parameter.numel()
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.requires_grad
        )
        print(
            "[Optimizer] SGD "
            f"lr={self.args.lr}, momentum={self.args.momentum}, "
            f"weight_decay={self.args.weight_decay}, "
            f"trainable_params={trainable:,}"
        )
        
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer=optimizer,
            step_size=5,
            gamma=0.1,
        )

        return [optimizer], [scheduler]

    def forward(self, data):
        return self.model(data)
    
    def training_step(self, batch, batch_idx):
        features = self(batch)
        loss, loss_dict = loss_fn(self.args, features)
        self.log('train_loss', loss, on_step=False, on_epoch=True)
        bar_names = {
            "domain_kd": "DOMAIN",
            "modality_kd": "MODALITY",
        }
        for key, bar_name in bar_names.items():
            self.log(
                bar_name,
                loss_dict[key],
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )
        return loss
    
    def validation_step(self, batch, batch_idx, dataloader_idx):
        mode = "sketch" if dataloader_idx == 0 else "photo"
        outputs = self.val_step_outputs_sk if mode == "sketch" else self.val_step_outputs_ph
        outputs.append(self.model.extract_feature(batch, mode).cpu())

    def on_validation_epoch_end(self):
        self.report.record(
            "student", self.current_epoch + 1,
            torch.cat(self.val_step_outputs_sk), torch.cat(self.val_step_outputs_ph),
            self.device,
        )
        self.val_step_outputs_sk.clear()
        self.val_step_outputs_ph.clear()
