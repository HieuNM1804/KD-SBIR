"""Inference paths from the two upstream implementations, isolated from their trainers."""
import ast
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from src.benchmark_downloads import download_verified
from src.encoder_cost_models import SPECS, vit_flops

# These are digests of the exact Git blobs, before Windows newline conversion.
SOURCES = {
    "clipat": {
        "repo": "aneeshan95/Sketch_LVM",
        "revision": "ca33be98cb9f986813f611c997ceaa474b0bc96e",
        "files": {
            "src/clip/model.py": "766bdb44d5bfe052235c4719fc8468a7298cf559089d2b68d8b95f8708c3b519",
            "src/model_LN_prompt.py": "9df4e2ccf70e8601ca4ed286719f0fb704d4f08c7e5ab9f1565f4c90f4135006",
        },
    },
    "seco": {
        "repo": "iamclone-rs/ECCV",
        "revision": "c3ac5dfe6502ed0d6ef5e33ae7506697e804b180",
        "files": {
            "clip/model.py": "5a54e75ba937f959489b94b0ccf744cb88d2a703ce63f1defd06545c4196337c",
            "src/coprompt.py": "55f6783fdc6cc8ab5977be78d317b2037f31779dabc81cec6683e867141f1093",
            "src/model.py": "4fff88cc4252c2889c90d0bed80629d3f6ad712fa00b0e197ed941a97cd7334c",
        },
    },
}


def upstream_files(root, key, online):
    spec = SOURCES[key]
    revision, repo = spec["revision"], spec["repo"]
    result = {}
    for name, digest in spec["files"].items():
        path = Path(root) / "upstream" / key / revision / name
        if online:
            download_verified([f"https://raw.githubusercontent.com/{repo}/{revision}/{name}",
                               f"https://cdn.jsdelivr.net/gh/{repo}@{revision}/{name}"],
                              path, digest)
        code = path.read_bytes()
        if hashlib.sha256(code).hexdigest() != digest:
            raise ValueError(f"Upstream source checksum mismatch: {path}")
        result[name] = code
    return result


def _definitions(files, name, select=None, **scope):
    """Use the pinned methods unchanged, without CLI parsing, Lightning or global imports.

    The two self-contained clip/model.py files contain the backbones. For the
    training modules only the selected inference definitions enter the namespace.
    """
    tree = ast.parse(files[name], filename=name)
    if select:
        body = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in select:
                methods = select[node.name]
                if methods:
                    body.extend(fn for fn in node.body
                                if isinstance(fn, ast.FunctionDef) and fn.name in methods)
                else:
                    body.append(node)
        tree.body = body
    namespace = dict(__name__="sbir_upstream", torch=torch, nn=nn, F=F, **scope)
    exec(compile(tree, name, "exec"), namespace)
    return SimpleNamespace(**namespace)


def _size(*modules):
    return sum(p.numel() for module in modules for p in module.parameters())


class ClipAT(nn.Module):
    """Sketch_LVM LN_prompt, category-level sketch and image prompts."""
    def __init__(self, raw, encode):
        super().__init__()
        self.clip = raw
        self.encode = encode
        self.sk_prompt = nn.Parameter(torch.randn(3, 768))
        self.img_prompt = nn.Parameter(torch.randn(3, 768))

    def forward(self, images, modality):
        features = self.encode(self, images, "image" if modality == "photo" else "sketch")
        return F.normalize(features.float(), dim=-1)

    def counts(self):
        vision = _size(self.clip.visual)
        return dict(vision_parameters=vision, query_parameters=vision + self.sk_prompt.numel(),
                    deployed_parameters=vision + self.sk_prompt.numel() + self.img_prompt.numel())


class SeCo(nn.Module):
    """ECCV CustomCLIP.extract_feature, including the original per-call text path."""
    def __init__(self, raw, classes, prompts, methods):
        super().__init__()
        args = SimpleNamespace(n_ctx=2, img_ctx=2, prompt_depth=12, max_size=224)
        self.classes = classes
        self.dtype = raw.dtype
        self.get_logits = methods.get_logits.__get__(self)
        self.extract_feature = methods.extract_feature.__get__(self)
        # The prompt learners use just the token embedding and the model dtype.
        # Keep their original input fields without registering an extra CLIP.
        self.token_embedding = raw.token_embedding
        context = SimpleNamespace(visual=raw.visual, ln_final=raw.ln_final,
                                  token_embedding=self.token_embedding, dtype=self.dtype)
        self.prompt_learner_photo = prompts.MultiModalPromptLearner(args, context, type="photo")
        self.prompt_learner_sketch = prompts.MultiModalPromptLearner(args, context, type="sketch")
        self.ph_encoder = copy.deepcopy(raw.visual)
        self.sk_encoder = raw.visual
        self.text_encoder = prompts.TextEncoder(raw, args)
        self.logit_scale = raw.logit_scale
        self.adapter_photo = prompts.Adapter(512, 4).to(self.dtype)
        self.adapter_text = prompts.Adapter(512, 4).to(self.dtype)
        self.image_adapter_m = self.text_adapter_m = 0.1

    def forward(self, images, modality):
        return self.extract_feature(images, self.classes, type=modality)

    def counts(self):
        vision = _size(self.sk_encoder)
        text = _size(self.text_encoder, self.token_embedding)
        prompt = _size(self.prompt_learner_sketch)
        adapters = _size(self.adapter_photo, self.adapter_text)
        return dict(vision_parameters=vision, text_parameters=text, sketch_prompt_parameters=prompt,
                    adapter_parameters=adapters, deployed_parameters=_size(self),
                    query_parameters=vision + text + prompt + adapters + self.logit_scale.numel())


class CachedSeCo(nn.Module):
    """Materialize the exact inputs to the upstream visual towers once per modality."""
    def __init__(self, original, example, *, sketch_only=False):
        super().__init__()
        self.sketch = original.sk_encoder
        self.photo = original.ph_encoder
        self.adapter = original.adapter_photo
        self.mix = original.image_adapter_m
        self.contexts = {}
        self.max_error = {}
        for modality in (("sketch",) if sketch_only else ("sketch", "photo")):
            def remember(_module, inputs):
                self.contexts[modality] = (inputs[1], inputs[2])

            hook = getattr(self, modality).register_forward_pre_hook(remember)
            try:
                reference = original(example, modality)
            finally:
                hook.remove()
            cached = self(example, modality).cpu().float()
            reference = reference.cpu().float()
            torch.testing.assert_close(cached, reference, rtol=1e-4, atol=1e-5)
            self.max_error[modality] = (cached - reference).abs().max().item()

    def forward(self, images, modality):
        features = getattr(self, modality)(images, *self.contexts[modality])
        features = self.mix * self.adapter(features) + (1 - self.mix) * features
        return features / features.norm(dim=-1, keepdim=True)

    def counts(self):
        first, deep = self.contexts["sketch"]
        return dict(vision_parameters=_size(self.sketch), adapter_parameters=_size(self.adapter),
                    cached_prompt_elements=first.numel() + sum(p.numel() for p in deep),
                    query_parameters=_size(self.sketch, self.adapter), deployed_parameters=_size(self))


def baseline(key, files, weights, classes, device, precision, seed):
    """Use original OpenAI weights and upstream initialization, no training objects."""
    from clip import clip
    torch.manual_seed(seed)
    state = dict(torch.jit.load(str(weights), map_location="cpu").state_dict())
    if key == "clipat":
        backbone = _definitions(files, "src/clip/model.py")
        methods = _definitions(files, "src/model_LN_prompt.py", {"Model": ["forward"]})
        raw = backbone.build_model(state)
        if precision == "fp32":
            raw.float()
        for name in ("transformer", "token_embedding", "positional_embedding", "ln_final",
                     "text_projection", "logit_scale"):
            delattr(raw, name)
        model = ClipAT(raw, methods.forward)
    elif key == "seco":
        backbone = _definitions(files, "clip/model.py")
        methods = _definitions(files, "src/model.py", {"CustomCLIP": ["get_logits", "extract_feature"]})
        prompts = _definitions(files, "src/coprompt.py",
                               {"MultiModalPromptLearner": [], "Adapter": [], "TextEncoder": []},
                               clip=clip, device=device,
                               get_clones=lambda layer, n: nn.ModuleList(copy.deepcopy(layer) for _ in range(n)))
        # ECCV uses the CoOp text transformer and CoPrompt visual transformer.
        # Both frozen towers originate from the same OpenAI state dict.
        design = dict(trainer="CoOp", vision_depth=0, language_depth=0, vision_ctx=0, language_ctx=0)
        raw = backbone.CLIP(512, 224, 12, 768, 32, 77, 49408, 512, 8, 12, design)
        raw.visual = backbone.VisionTransformer_MaPLe(
            224, 32, 768, 12, 12, 512, dict(design, trainer="CoPrompt", maple_length=2))
        for name in ("input_resolution", "context_length", "vocab_size"):
            state.pop(name, None)
        if precision == "fp16":
            backbone.convert_weights(raw)
        raw.load_state_dict(state, strict=True)
        model = SeCo(raw, classes, prompts, methods)
    else:
        raise ValueError(key)
    return model.eval().requires_grad_(False).to(device)


def baseline_flops(key, classes):
    """Count the same dominant products as vit_flops, including unused SeCo logits."""
    if key == "clipat":
        return vit_flops(SPECS["clip_b32"], 3)
    counts = vit_flops(SPECS["clip_b32"], 2)
    parts = counts["breakdown"]
    parts["image_adapter"] = 4 * 512 * 128
    if key == "seco":
        n, t, w = classes, 77, 512
        parts.update(
            text_qkv_and_output=n * 12 * 2 * t * 4 * w * w,
            text_attention_qk_av=n * 12 * 4 * t * t * w,
            text_mlp=n * 12 * 4 * t * w * 2048,
            text_projection=2 * n * w * 512,
            prompt_projections=2 * (2 + 11 * n * 2) * w * 768,
            text_adapter=n * 4 * 512 * 128,
            image_text_logits=2 * n * 512,
        )
    elif key != "seco_cached":
        raise ValueError(key)
    counts["total"] = sum(parts.values())
    return counts
