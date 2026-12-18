"""Frozen Table 7 visual encoders on conventional unseen sketch-to-photo retrieval."""

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path

import torch

from src.retrieval import DATASET_ROOTS, evaluate, format_scores, validation_loaders
from src.weights import TEACHERS


def checkpoint_path(key, models_dir):
    spec = TEACHERS[key]
    if models_dir is None:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo_id=spec["repository"], filename=spec["filename"],
                                    revision=spec["revision"]))
    else:
        path = models_dir / key / spec["filename"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Wrong checkpoint for {key}: {path}")
    return path


def load_teacher(key, models_dir, device):
    import open_clip

    spec = TEACHERS[key]
    path = checkpoint_path(key, models_dir)
    config = open_clip.get_pretrained_cfg(spec["model"], spec["pretrained"])
    if not config:
        raise ValueError(f"Unknown OpenCLIP pretrained tag for {key}")
    # Local checkpoints do not automatically inherit the pretrained tag's activation.
    model = open_clip.create_model(
        spec["model"], pretrained=str(path), device=device,
        precision="fp16" if device.type == "cuda" else "fp32",
        force_quick_gelu=bool(config.get("quick_gelu", False)),
    )
    return model.visual.eval().requires_grad_(False)


def write_results(output, rows):
    for suffix in ("csv", "json"):
        target = output / f"results.{suffix}"
        tmp = target.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            if suffix == "csv":
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            else:
                json.dump(rows, stream, indent=2, allow_nan=False)
        tmp.replace(target)


def run(args):
    device = torch.device(args.device)
    output = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    print(f"Results: {output}", flush=True)
    loaders = {name: validation_loaders(getattr(args, name + "_root"), name,
                                       args.batch_size, args.workers, device)
               for name in args.datasets}
    rows = []
    for key in args.teachers:
        print(f"Loading {key}", flush=True)
        visual = load_teacher(key, args.models_dir, device)
        dtype = visual.conv1.weight.dtype
        for name, pair in loaders.items():
            scores = evaluate(lambda x, _: visual(x.to(dtype=dtype)), pair, name, device)
            rows.append(dict(teacher=key, **scores, checkpoint_sha256=TEACHERS[key]["sha256"],
                             root=str(getattr(args, name + "_root")), dtype=str(dtype)))
            write_results(output, rows)
            print(f"{key} {name} {format_scores(scores)}", flush=True)
        del visual
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teachers", nargs="+", choices=list(TEACHERS), default=list(TEACHERS))
    p.add_argument("--datasets", nargs="+", choices=list(DATASET_ROOTS), default=list(DATASET_ROOTS))
    for name, root in DATASET_ROOTS.items():
        p.add_argument(f"--{name}-root", type=Path, default=Path(root))
    p.add_argument("--models-dir", type=Path, help="Local weights directory, disables downloads")
    p.add_argument("--output-dir", type=Path, default=Path("teacher_results"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", choices=["cpu", "cuda"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        p.error("Expected positive batch size and nonnegative worker count")
    return args


if __name__ == "__main__":
    run(parse_args())
