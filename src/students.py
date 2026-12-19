"""Student names and the original checkpoints used by the five KD runs."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch

from clip import clip
from clip.model import build_model


@dataclass(frozen=True)
class StudentSpec:
    name: str
    width: int
    text_width: int
    text_layers: int
    sha256: str
    revision: str = ""
    config_sha256: str = ""


STUDENTS = {
    "openai_b32": StudentSpec(
        "ViT-B/32", 768, 512, 12,
        "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    ),
    "tinyclip61m": StudentSpec(
        "TinyCLIP-ViT-61M-32-Text-29M", 640, 512, 9,
        "0c0670dfa6fbf32c3158ef57b10772d5c9668093bda676d78e1452268585d230",
        "94cbbea5c7949cfe7bdafde64bcea5e403f59852",
        "40a59f3db33a1df844687e94f25b186bf187bec1d8d1389f0f88b1ab013e233b",
    ),
    "tinyclip45m": StudentSpec(
        "TinyCLIP-ViT-45M-32-Text-18M", 549, 510, 12,
        "9739fe1783f1d75eb6246a276b0865da6a965ac6b730b5ca1e02e1740e6444b7",
    ),
    "tinyclip40m": StudentSpec(
        "TinyCLIP-ViT-40M-32-Text-19M", 512, 512, 6,
        "1b08131ac0ac54429aab216c397c550527d31f5682afb5d21d35091ad39538ae",
        "886b932a36b8fa6c18a8e423a67ca21af5316af8",
        "b786ac49b5cdcb16496a33c8ab4884de036b2f64de27d0b73caf8391f94c9bee",
    ),
    "tinyclip22m": StudentSpec(
        "TinyCLIP-ViT-22M-32-Text-10M", 370, 509, 12,
        "fadfe0486c7eb64208d2cfe4dec08120b284a37a11dc2c63cb5dfbac0ed4f018",
    ),
}

TOKENIZER_SHA256 = "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842"


def student_key(value):
    """Accept the old --backbone names and the TinyCLIP suite's short keys."""
    normalized = value.lower().removeprefix("clip ")
    for key, spec in STUDENTS.items():
        if normalized in {key, spec.name.lower()}:
            return key
        if key.startswith("tinyclip"):
            short = key.removeprefix("tinyclip")
            if normalized in {short, f"tinyclip-{short}"}:
                return key
    return value  # argparse reports the list of supported choices.


def _verified_file(path, digest, url=None):
    if not path.is_file():
        if url is None:
            raise FileNotFoundError(f"Missing student weights or config: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
    else:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong or damaged student checkpoint file: {path}")
    return path


def student_weights(key, weights=None):
    """Fetch only the chosen model. An explicit file or directory is offline."""
    spec = STUDENTS[key]
    if key == "openai_b32":
        if weights is None:
            return Path(clip.download_model(spec.name))
        return _verified_file(Path(weights), spec.sha256)

    folder = Path.home() / ".cache" / "kd_sbir" / key
    if spec.revision:
        if weights is not None:
            folder = Path(weights)
        base = f"https://huggingface.co/wkcn/{spec.name}-LAION400M/resolve/{spec.revision}"
        for name, digest in (
            ("config.json", spec.config_sha256),
            ("tokenizer.json", TOKENIZER_SHA256),
            ("model.safetensors", spec.sha256),
        ):
            _verified_file(folder / name, digest, f"{base}/{name}" if weights is None else None)
        return folder

    name = spec.name.replace("TinyCLIP-", "TinyCLIP-auto-") + "-LAION400M.pt"
    if weights is not None:
        return _verified_file(Path(weights), spec.sha256)
    base = "https://github.com/wkcn/TinyCLIP-model-zoo/releases/download/checkpoints"
    return _verified_file(folder / name, spec.sha256, f"{base}/{name}")


def load_student(key, weights=None):
    source = student_weights(key, weights)
    if key == "openai_b32":
        state = torch.jit.load(str(source), map_location="cpu").state_dict()
        model = build_model(state)
    else:
        from src.tinyclip_student import load_tinyclip
        model = load_tinyclip(STUDENTS[key], source)
    return model.eval().requires_grad_(False)
