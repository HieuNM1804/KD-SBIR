"""Resolve Sketchy and obtain verified upstream backbones outside measured regions."""
from pathlib import Path

from src.benchmark_downloads import download_verified, matches, reuse_verified
from src.encoder_cost_models import SPECS


def working_directory():
    return Path("/content") if Path("/content").is_dir() else Path.cwd()


def models_directory(explicit=None):
    return Path(explicit).resolve() if explicit else working_directory() / "encoder_cost_models"


def dataset_directory(explicit=None, *, synthetic=False):
    candidates = [Path(explicit)] if explicit else [Path("/content/sketchy/Sketchy"), Path("/content/Sketchy")]
    for path in candidates:
        if (path / "sketch").is_dir() and (synthetic or (path / "photo").is_dir()):
            return path.resolve()
    if synthetic:
        raise FileNotFoundError("Pass --root pointing to the Sketchy folder containing sketch/")
    raise FileNotFoundError("Pass --root pointing to the Sketchy folder containing sketch/ and photo/")


def ensure_models(keys, models_root, mode):
    print(f"Model source {models_root} ({mode})", flush=True)
    for key in keys:
        spec = SPECS[key]
        files = {spec["filename"]: spec["sha256"]}
        if key == "tinyclip_61m":
            files["config.json"] = spec["config_sha256"]
        for name, digest in files.items():
            target = models_root / spec["directory"] / name
            if mode == "offline":
                if not matches(target, digest):
                    raise ValueError(f"Missing or invalid offline weight/config: {target}")
                continue
            if key == "clip_b32":
                if reuse_verified(target, [Path.home() / ".cache/clip/ViT-B-32.pt"], digest):
                    continue
                urls = [spec["url"], *spec["fallback_urls"]]
            else:
                urls = [f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{name}"]
            download_verified(urls, target, digest, timeout=180)
