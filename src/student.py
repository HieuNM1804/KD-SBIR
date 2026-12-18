"""Supervised visual prompting with paired positives and random negatives."""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from clip import clip
from clip.model import build_model
from src.visual_prompts import IndependentVisualPromptLearner
from src.weights import STUDENTS


def load_backbone(weights, device):
    if weights is None:
        weights = Path(clip.download_model("ViT-B/32"))
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != STUDENTS["openai_b32"]["sha256"]:
            raise ValueError(f"Expected original OpenAI ViT-B/32 checkpoint: {weights}")
    state = torch.jit.load(str(weights), map_location="cpu").state_dict()
    model = build_model(state)
    if device.type == "cpu":
        model.float()
    return model.eval().requires_grad_(False).to(device)


class PromptStudent(nn.Module):
    def __init__(self, backbone, classes, n_ctx_visual, prompt_depth, seed):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        if not 1 <= prompt_depth <= backbone.visual.transformer.layers:
            raise ValueError("Prompt depth exceeds visual backbone depth")
        width = backbone.visual.ln_pre.normalized_shape[0]
        self.prompts = nn.ModuleDict()
        for mode, offset in (("photo", 201), ("sketch", 202)):
            self.prompts[mode] = IndependentVisualPromptLearner(
                n_ctx_visual, width, seed + offset, prompt_depth
            )
            descriptions = [f"a {mode} of a {name.replace('_', ' ')}." for name in classes]
            tokens = clip.tokenize(descriptions).to(backbone.logit_scale.device)
            with torch.no_grad():
                bank = F.normalize(backbone.encode_text(tokens).float(), dim=-1)
            self.register_buffer(f"{mode}_text", bank, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def encode(self, x, mode):
        features = self.backbone.visual(x.to(self.backbone.dtype), *self.prompts[mode]())
        return F.normalize(features.float(), dim=-1)

    def forward(self, sketches, photos, labels, negatives, margin, lambda_domain, lambda_modality):
        sk = self.encode(sketches, "sketch")
        ph = self.encode(photos, "photo")
        scale = self.backbone.logit_scale.float().exp().detach()
        sketch_ce = F.cross_entropy(scale * (sk @ self.sketch_text.T), labels)
        photo_ce = F.cross_entropy(scale * (ph @ self.photo_text.T), labels)
        triplet = paired_triplet(sk, ph, negatives, margin)
        loss = lambda_domain * triplet + lambda_modality * (sketch_ce + photo_ce)
        return loss, dict(triplet=triplet, sketch_ce=sketch_ce, photo_ce=photo_ce)


def sample_negatives(labels, generator):
    """Sample a photo uniformly from other-class rows. Never inspect similarities."""
    allowed = labels[:, None] != labels[None, :]
    if not allowed.any():
        return None
    return torch.multinomial(allowed.float(), 1, generator=generator).squeeze(1)


def paired_triplet(sk, ph, negatives, margin):
    """One paired positive and one sampled negative per normalized sketch."""
    if negatives is None:
        raise ValueError("Skip single-class batches before computing any loss")
    positive_distance = 1 - (sk * ph).sum(dim=-1)
    negative_distance = 1 - (sk * ph[negatives]).sum(dim=-1)
    return F.relu(margin + positive_distance - negative_distance).mean()
