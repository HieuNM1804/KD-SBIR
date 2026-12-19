"""Frozen TinyCLIP image and text encoders from the matching KD branches."""

import inspect

import torch
from torch import nn


def _append(hidden, prompt):
    if prompt is None:
        return hidden
    tokens = prompt.to(hidden).unsqueeze(0).expand(hidden.shape[0], -1, -1)
    return torch.cat((hidden, tokens), dim=1)


class TinyCLIPStudent(nn.Module):
    """Keep the original text tower and replace visual prompts at each block."""

    def __init__(self, model, tokenizer, *, huggingface):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.huggingface = huggingface
        if huggingface:
            vision = model.vision_model
            self.visual_width = vision.config.hidden_size
            self.visual_layers = len(vision.encoder.layers)
            self.context_length = model.config.text_config.max_position_embeddings
            # Some Transformers versions combine the two attention masks.
            params = inspect.signature(vision.encoder.layers[0].forward).parameters
            self.mask_args = {k: None for k in ("attention_mask", "causal_attention_mask")
                              if k in params}
        else:
            # conv1.out_channels still refers to the width before physical pruning.
            self.visual_width = model.visual.conv1.weight.shape[0]
            self.visual_layers = len(model.visual.transformer.resblocks)
            self.context_length = model.text_encoder_without_ddp.context_length

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    def tokenize(self, texts):
        if self.huggingface:
            return self.tokenizer(
                list(texts), padding="max_length", truncation=True,
                max_length=self.context_length, return_tensors="pt",
            )["input_ids"]
        return self.tokenizer(list(texts), context_length=self.context_length)

    def encode_text(self, tokens):
        if self.huggingface:
            outputs = self.model.text_model(input_ids=tokens)
            return self.model.text_projection(outputs.pooler_output)
        return self.model.encode_text(tokens)

    def visual(self, images, prompt=None, compound_prompts=None):
        if self.huggingface:
            vision = self.model.vision_model
            embeddings = vision.embeddings(images)
            hidden = vision.pre_layrnorm(_append(embeddings, prompt))
            layers = vision.encoder.layers
        else:
            vision = self.model.visual
            patches = vision.conv1(images).flatten(2).transpose(1, 2)
            cls = vision.class_embedding.to(patches).expand(len(images), 1, -1)
            embeddings = torch.cat((cls, patches), 1) + vision.positional_embedding.to(patches)
            hidden = vision.ln_pre(_append(embeddings, prompt))
            layers = vision.transformer.resblocks

        # Keep batch first for prompt replacement, including the pruned models
        # whose attention blocks internally use sequence-first tensors.
        deep = compound_prompts or []
        for i, block in enumerate(layers):
            if prompt is not None and 1 <= i <= len(deep):
                hidden = _append(hidden[:, :-len(prompt)], deep[i - 1])
            if self.huggingface:
                result = block(hidden, **self.mask_args)
                hidden = result[0] if isinstance(result, (tuple, list)) else result
            else:
                hidden = block(hidden.transpose(0, 1)).transpose(0, 1)
        if self.huggingface:
            return self.model.visual_projection(vision.post_layernorm(hidden[:, 0]))
        return vision.ln_post(hidden[:, 0]) @ vision.proj


def _load_huggingface(folder):
    from transformers import AutoTokenizer, CLIPModel

    model = CLIPModel.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    return TinyCLIPStudent(model, tokenizer, huggingface=True)


def _load_pruned(path):
    from src.tinyclip_vendor.model import CLIP, load_pruned_model, prune_model
    from src.tinyclip_vendor.tokenizer import tokenize

    # The official 22M and 45M weights store pruned tensors in a 12-layer CLIP.
    model = CLIP(
        embed_dim=512,
        vision_cfg=dict(image_size=224, layers=12, width=768, patch_size=32),
        text_cfg=dict(context_length=77, vocab_size=49408, width=512, heads=8, layers=12),
        mask_image=True, mask_text=True,
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    load_pruned_model(model, payload.get("state_dict", payload))
    return TinyCLIPStudent(prune_model(model), tokenize, huggingface=False)


def load_tinyclip(spec, source):
    student = _load_huggingface(source) if spec.revision else _load_pruned(source)
    if student.huggingface:
        config = student.model.config
        text = config.text_config
        actual = (text.hidden_size, text.num_hidden_layers, config.projection_dim)
    else:
        text = student.model.text_encoder_without_ddp
        actual = (text.token_embedding.embedding_dim, len(text.transformer.resblocks),
                  student.model.visual.proj.shape[1])
    expected = (spec.text_width, spec.text_layers, 512)
    if actual != expected or (student.visual_width, student.visual_layers) != (spec.width, 12):
        raise ValueError(f"Unexpected architecture for {spec.name}")
    if torch.cuda.is_available():
        student.half()
    return student.eval().requires_grad_(False)
