import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.nn import functional as F
from torchmetrics.functional.retrieval import (
    retrieval_average_precision,
    retrieval_precision,
)
from clip import clip
from src.losses import loss_fn
from src.students import load_student


def _retrieval_metrics(
    query_features,
    gallery_features,
    query_labels,
    gallery_labels,
    dataset,
):
    query_labels = query_labels.cpu()
    gallery_labels = gallery_labels.cpu()
    ap = torch.zeros(len(query_features))
    precision_at_k = torch.zeros(len(query_features))
    if dataset == "sketchy_2":
        map_k = 200
        p_k = 200
    else:
        map_k = 0
        p_k = 200 if dataset == "quickdraw" else 100

    for index, query_feature in enumerate(query_features):
        cosine = F.cosine_similarity(
            query_feature.unsqueeze(0), gallery_features
        ).cpu()
        score = ((cosine + 1.0) * 0.5).clamp(
            min=torch.finfo(cosine.dtype).eps,
            max=1.0,
        )
        target = gallery_labels.eq(query_labels[index])
        if map_k:
            ap[index] = retrieval_average_precision(
                score,
                target,
                top_k=min(map_k, len(gallery_features)),
            )
        else:
            ap[index] = retrieval_average_precision(score, target)
        precision_at_k[index] = retrieval_precision(
            score,
            target,
            top_k=p_k,
        )

    return ap.mean(), precision_at_k.mean(), map_k, p_k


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
    ):
        super().__init__()
        self.cfg = cfg
        freeze_clip(clip_model)
        self.clip_model = clip_model
        self.dtype = clip_model.dtype

        if hasattr(clip_model, "visual_width"):
            visual_width = clip_model.visual_width
            visual_layers = clip_model.visual_layers
            tokenize = clip_model.tokenize
        else:
            visual_width = clip_model.visual.ln_pre.normalized_shape[0]
            visual_layers = clip_model.visual.transformer.layers
            tokenize = clip.tokenize
        prompt_depth = min(cfg.prompt_depth, visual_layers)
        self.classnames = tuple(classnames)
        self.image_text_active = cfg.lambda_modality > 0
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
            tokenize(photo_texts),
            persistent=False,
        )
        self.register_buffer(
            "_student_sketch_tokens",
            tokenize(sketch_texts),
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

        print(
            "[Student] frozen text encoder with fixed modality templates; "
            "independent deep visual prompts; "
            f"n_ctx_visual={cfg.n_ctx_visual}, "
            f"prompt_depth={prompt_depth}"
        )
        print(
            "[Domain CE] sketch-to-photo -> "
            f"active={cfg.lambda_domain > 0}, lambda={cfg.lambda_domain}, "
            f"temperature={cfg.kd_temperature}"
        )
        print(
            "[Modality CE] photo-text + sketch-text -> "
            f"lambda={cfg.lambda_modality}, "
            f"photo_temperature={cfg.photo_text_kd_temperature}, "
            f"sketch_temperature={cfg.sketch_text_kd_temperature}"
        )

    def train(self, mode=True):
        super().train(mode)
        self.clip_model.eval()
        return self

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
        photo_tensor, sk_tensor, labels = x
        photo_features = self.encode_student_image(photo_tensor, "photo")
        sketch_features = self.encode_student_image(sk_tensor, "sketch")
        student_photo_text = (
            F.normalize(self.get_student_text_features("photo"), dim=-1)
            if self.image_text_active
            else None
        )
        student_sketch_text = (
            F.normalize(self.get_student_text_features("sketch"), dim=-1)
            if self.image_text_active
            else None
        )
        return (
            photo_features,
            sketch_features,
            student_sketch_text,
            student_photo_text,
            labels,
        )

    def extract_feature(self, image, modality):
        return self.encode_student_image(image, modality)


class ZS_SBIR(pl.LightningModule):
    def __init__(self, args, classnames):
        super().__init__()
        self.args = args
        self.save_hyperparameters(vars(args), logger=False)
        clip_model = load_student(args.student, args.weights)

        self.distance_fn = lambda x, y: F.cosine_similarity(x, y)
        self.best_precision = 0.0
        self.retrieval_history = []

        self.model = CustomCLIP(
            cfg=args,
            clip_model=clip_model,
            classnames=classnames,
        )

        self.val_step_outputs_sk = []
        self.val_step_outputs_ph = []

    def on_save_checkpoint(self, checkpoint):
        # Full checkpoints include the frozen backbone. Release cached blocks
        # before serialization on memory-constrained CUDA hosts.
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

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
            "domain_ce": "DOMAIN",
            "modality_ce": "MODALITY",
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
        image_tensor, label = batch
        if dataloader_idx == 0:
            feat = self.model.extract_feature(image_tensor, "sketch")
            self.val_step_outputs_sk.append((feat, label))
        else:
            feat = self.model.extract_feature(image_tensor, "photo")
            self.val_step_outputs_ph.append((feat, label))

    def on_validation_epoch_end(self):
        query_features = torch.cat(
            [features for features, _ in self.val_step_outputs_sk]
        )
        gallery_features = torch.cat(
            [features for features, _ in self.val_step_outputs_ph]
        )
        sketch_labels = torch.cat(
            [labels for _, labels in self.val_step_outputs_sk]
        ).cpu()
        photo_labels = torch.cat(
            [labels for _, labels in self.val_step_outputs_ph]
        ).cpu()

        mAP, precision, map_k, p_k = _retrieval_metrics(
            query_features,
            gallery_features,
            sketch_labels,
            photo_labels,
            self.args.dataset,
        )
        self.log("mAP", mAP, on_step=False, on_epoch=True)
        self.log("precision", precision, on_step=False, on_epoch=True)
        if not self.trainer.sanity_checking and self.global_step > 0:
            self.retrieval_history.append({
                "epoch": self.current_epoch + 1,
                "mAP": mAP.item(),
                "map_k": map_k or "all",
                "precision": precision.item(),
                "p_k": p_k,
            })
            self.best_precision = max(
                self.best_precision,
                precision.item(),
            )

        if map_k:
            print(
                f"mAP@{map_k}: {mAP.item()}, P@{p_k}: {precision}, "
                f"Best P@{p_k}: {self.best_precision}"
            )
        else:
            print(
                f"mAP@all: {mAP.item()}, P@{p_k}: {precision}, "
                f"Best P@{p_k}: {self.best_precision}"
            )
        train_loss = self.trainer.callback_metrics.get("train_loss")
        if train_loss is not None:
            print(f"Train loss (epoch avg): {train_loss.item():.6f}")

        self.val_step_outputs_sk.clear()
        self.val_step_outputs_ph.clear()
