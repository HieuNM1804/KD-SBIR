import torch
import torch.nn as nn
from torch.nn import functional as F

from clip import clip
from clip.model import build_model


def _load_clip_model(backbone):
    model_path = clip.download_model(backbone)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = model.state_dict()
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    return build_model(state_dict)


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

        visual_width = clip_model.visual.ln_pre.normalized_shape[0]
        prompt_depth = min(
            cfg.prompt_depth,
            clip_model.visual.transformer.layers,
        )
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
            "_photo_tokens",
            clip.tokenize(photo_texts),
            persistent=False,
        )
        self.register_buffer(
            "_sketch_tokens",
            clip.tokenize(sketch_texts),
            persistent=False,
        )
        self.register_buffer(
            "_photo_text_features",
            None,
            persistent=False,
        )
        self.register_buffer(
            "_sketch_text_features",
            None,
            persistent=False,
        )

    def train(self, mode=True):
        super().train(mode)
        self.clip_model.eval()
        return self

    def get_visual_prompt(self, modality):
        if modality == "photo":
            return self.photo_visual_prompt()
        return self.sketch_visual_prompt()

    def get_text_features(self, modality):
        feature_name = f"_{modality}_text_features"
        features = getattr(self, feature_name)
        if features is None:
            tokens = getattr(self, f"_{modality}_tokens")
            with torch.no_grad():
                features = F.normalize(
                    self.clip_model.encode_text(tokens).float(),
                    dim=-1,
                )
            setattr(self, feature_name, features)
        return features

    def encode_image(self, image, modality):
        visual_prompt, compound_prompts = self.get_visual_prompt(modality)
        features = self.clip_model.visual(
            image.type(self.dtype),
            visual_prompt,
            compound_prompts,
        )
        return features / features.norm(dim=-1, keepdim=True)

    def forward(self, x):
        photo_tensor, sk_tensor, labels = x
        photo_features = self.encode_image(photo_tensor, "photo")
        sketch_features = self.encode_image(sk_tensor, "sketch")
        photo_text = (
            F.normalize(self.get_text_features("photo"), dim=-1)
            if self.image_text_active
            else None
        )
        sketch_text = (
            F.normalize(self.get_text_features("sketch"), dim=-1)
            if self.image_text_active
            else None
        )
        return (
            photo_features,
            sketch_features,
            sketch_text,
            photo_text,
            labels,
        )
