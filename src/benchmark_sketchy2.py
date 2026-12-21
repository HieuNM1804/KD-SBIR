"""Compare SBIR inference on a shared Sketchy-Ext-2 split. Never trains a model."""
import argparse
from datetime import datetime, timezone
import gc
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch

from src.benchmark_baselines import SOURCES, CachedSeCo, baseline, baseline_flops, upstream_files
from src.benchmark_report import LABELS, device_lines, environment, save
from src.cost_runtime import dataset_directory, ensure_models, models_directory, working_directory
from src.encoder_cost_models import SPECS, load_model, parameter_counts, set_precision, vit_flops
from src.sketchy_latency import (
    build_gallery, make_protocol, measure_e2e, measure_encoder, preprocessing, profile_flops,
    synthetic_gallery, REFERENCE_GALLERY_SIZE,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Sketchy root containing sketch/ and photo/")
    parser.add_argument("--models-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--download-mode", choices=("online", "offline"), default="online")
    parser.add_argument("--models", nargs="+", choices=tuple(LABELS), default=list(LABELS))
    parser.add_argument("--devices", nargs="+", choices=("cuda", "cpu"), default=["cuda", "cpu"])
    parser.add_argument("--e2e-device", choices=("cuda", "cpu"))
    parser.add_argument("--synthetic-gallery", action="store_true",
                        help="Search 12,552 seeded, normalized random vectors. Still uses real sketches.")
    parser.add_argument("--e2e-only", action="store_true",
                        help="Skip encoder timing and FLOP profiling. Load models only on the E2E device.")
    parser.add_argument("--gpu-precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--cpu-precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--gallery-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2, help="Gallery loading only")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, help="Shared count unless overridden per stage")
    parser.add_argument("--gpu-iterations", type=int, help="GPU encoder calls (default 1000)")
    parser.add_argument("--cpu-iterations", type=int, help="CPU encoder calls (default 100)")
    parser.add_argument("--e2e-iterations", type=int, help="Distinct retrieval queries (default 1000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-prompts", type=Path, help="Optional main teacher cache")
    parser.add_argument("--clip-prompts", type=Path, help="Optional main student checkpoint")
    parser.add_argument("--tiny-prompts", type=Path, help="Optional TinyCLIP student checkpoint")
    args = parser.parse_args(argv)
    if args.e2e_device is None:
        args.e2e_device = args.devices[0] if args.e2e_only else "cuda"
    if args.e2e_device not in args.devices:
        parser.error("--e2e-device must also be in --devices")
    if len(set(args.devices)) != len(args.devices) or len(set(args.models)) != len(args.models):
        parser.error("List each model and device only once")
    if args.e2e_only:
        args.devices = [args.e2e_device]
    for stage, default in (("gpu", 1000), ("cpu", 100), ("e2e", 1000)):
        key = f"{stage}_iterations"
        if getattr(args, key) is None:
            setattr(args, key, args.iterations if args.iterations is not None else default)
        if getattr(args, key) < 1:
            parser.error(f"--{stage}-iterations must be positive")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be positive")
    if min(args.cpu_threads, args.gallery_batch_size) < 1 or min(args.warmup, args.workers) < 0:
        parser.error("Check CPU threads, batch size, workers, warm-up and iteration counts")
    return args


def prepare(args):
    keys = list(dict.fromkeys("clip_b32" if key not in SPECS else key for key in args.models))
    ensure_models(keys, args.models_root, args.download_mode)
    required = {"seco" if k == "seco_cached" else k for k in args.models}
    return {key: upstream_files(args.models_root, key, args.download_mode == "online")
            for key in SOURCES if key in required}


def load_group(key, args, protocol, files, device, precision, example):
    if key in SPECS:
        teacher = key == "dfn5b_h14"
        tokens = 9 if teacher else 3
        checkpoint = {"dfn5b_h14": args.teacher_prompts, "clip_b32": args.clip_prompts,
                      "tinyclip_61m": args.tiny_prompts}[key]
        model, origin = load_model(key, args.models_root, tokens, 12, args.seed, checkpoint)
        counts = parameter_counts(model, teacher)
        set_precision(model, key, device, precision)
        metadata = dict(parameters=counts, flops=vit_flops(SPECS[key], tokens),
                        prompt_source=origin, prompt_tokens=tokens, prompt_depth=12)
        return {key: (model, metadata)}

    spec = SPECS["clip_b32"]
    weights = args.models_root / spec["directory"] / spec["filename"]
    model = baseline(key, files[key], weights, protocol.seen, device, precision, args.seed)
    variants = {key: model} if key in args.models else {}
    if key == "seco" and "seco_cached" in args.models:
        variants["seco_cached"] = CachedSeCo(model, example, sketch_only=args.synthetic_gallery).eval()
    return {
        name: (encoder, dict(parameters=encoder.counts(), flops=baseline_flops(name, len(protocol.seen)),
                             prompt_source="upstream initialization, no fine-tuning",
                             prompt_tokens=3 if key == "clipat" else 2,
                             prompt_depth=1 if key == "clipat" else 12))
        for name, encoder in variants.items()
    }


@torch.inference_mode()
def run_group(key, args, files, protocol, device_name, output, report):
    device = torch.device(device_name)
    precision = args.gpu_precision if device_name == "cuda" else args.cpu_precision
    dtype = torch.float16 if precision == "fp16" else torch.float32
    transform = preprocessing(key in SOURCES)
    # Match the previous batch-1 cost experiment. E2E below uses real files.
    example = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(args.seed))
    example = example.to(device=device, dtype=dtype)
    print(f"Loading {key} | {device_name} {precision}", flush=True)
    variants = load_group(key, args, protocol, files, device, precision, example)

    for name, (model, metadata) in variants.items():
        details = report["models"].setdefault(name, dict(
            **metadata, name=LABELS[name], normalization="ImageNet" if key in SOURCES else "CLIP",
            backbone="clip_b32" if key in SOURCES else key))
        if details["parameters"] != metadata["parameters"]:
            raise RuntimeError(f"{name} parameter counts differ across devices")
        if name == "seco_cached":
            details.setdefault("cache_max_abs_error", {})[device_name] = model.max_error
        if args.e2e_only:
            continue
        print(f"  {LABELS[name]} | {details['parameters']['query_parameters']/1e6:.3f} M | "
              f"{details['flops']['total']/1e9:.3f} GFLOPs | encoder", flush=True)
        iterations = args.gpu_iterations if device_name == "cuda" else args.cpu_iterations
        values = measure_encoder(model, example, args.warmup, iterations)
        details[device_name] = values
        print(f"  {device_name} median {values['p50_ms']:.3f} ms", flush=True)
        if "profile" not in details:
            details["profile"] = profile_flops(model, example, details["flops"]["total"])
        save(output, report)

    if device_name != args.e2e_device:
        return
    builder = next(iter(variants))
    if args.synthetic_gallery:
        dim = SPECS[report["models"][builder]["backbone"]]["dim"]
        gallery, duration, digest = synthetic_gallery(dim, device, args.seed)
        origin = dict(kind="synthetic", seed=args.seed, sha256=digest, encoded_by=None)
    else:
        gallery, duration = build_gallery(variants[builder][0], protocol.photos, transform,
                                          device, dtype, args.gallery_batch_size, args.workers)
        origin = dict(kind="real", encoded_by=builder)
    print(f"  Gallery {origin['kind']} {tuple(gallery.shape)} built in {duration:.2f} s (excluded)", flush=True)
    for name, (model, _) in variants.items():
        details = report["models"][name]
        details["gallery"] = dict(**origin, seconds=duration,
                                  rows=len(gallery), dim=gallery.shape[1])
        print(f"  {LABELS[name]} | E2E {device_name}", flush=True)
        values = measure_e2e(model, protocol, transform, gallery, dtype)
        details["e2e"] = values
        print(f"  E2E P50 {values['p50_ms']:.3f} ms | P95 {values['p95_ms']:.3f} ms", flush=True)
        save(output, report)


def main(argv=None):
    args = parse_args(argv)
    if "cuda" in args.devices and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime or explicitly use --devices cpu --e2e-device cpu")
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args.root = dataset_directory(args.root, synthetic=args.synthetic_gallery)
    args.models_root = models_directory(args.models_root)
    args.output_dir = args.output_dir or working_directory() / "sketchy2_benchmark"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    env = environment()
    print(*device_lines(env, config), sep="\n", flush=True)
    protocol = make_protocol(args.root, args.warmup, args.e2e_iterations, args.seed,
                             synthetic=args.synthetic_gallery)
    manifest = protocol.manifest()
    if (protocol.sketch_count, manifest["gallery_size"]) != (12694, REFERENCE_GALLERY_SIZE):
        print("Warning: counts differ from the reference split (12,694 sketches / 12,552 photos). "
              "Check your dataset before reporting timings.", flush=True)
    print(f"Sketchy-Ext-2 | {protocol.sketch_count} sketches | "
          f"{manifest['gallery_size']} {manifest['gallery_type']} gallery vectors", flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir / (("synthetic_" if args.synthetic_gallery else "") + stamp)
    output.mkdir(parents=True)
    print("Results", output, flush=True)
    groups = list(dict.fromkeys("seco" if key == "seco_cached" else key for key in args.models))
    report = dict(
        complete=False, config=config, environment=env, protocol=manifest, models={},
        upstream={key: SOURCES[key] for key in groups if key in SOURCES},
        weights={key: value for key, value in SPECS.items()
                 if key in groups or (key == "clip_b32" and any(k in SOURCES for k in groups))},
        conventions=dict(
            parameters="Parameters on the sketch query path, excluding photo-only and training weights",
            flops="2 FLOPs/MAC, convolution, linear, QK, AV and projection products, per sketch",
            encoder="Not timed" if args.e2e_only else "Synchronized median of normalized batch-1 encoder on a resident 224x224 tensor",
            gallery="Seeded random Gaussian FP32 rows with unit L2 norm" if args.synthetic_gallery else "Real photo embeddings",
            e2e="Primed filesystem, file open to sorted scores and indices on CPU, one sketch at a time",
            accuracy="No training and no retrieval accuracy evaluation",
        ),
    )
    save(output, report)
    try:
        files = prepare(args)
        # Finish GPU results before the longer CPU timing phase. A fresh model
        # per device also prevents lossy FP16 conversions leaking into FP32 runs.
        for device_name in args.devices:
            for key in groups:
                run_group(key, args, files, protocol, device_name, output, report)
                gc.collect()
                if device_name == "cuda":
                    torch.cuda.empty_cache()
        required = ("e2e",) if args.e2e_only else (*args.devices, "e2e", "profile")
        report["complete"] = all(
            all(stage in report["models"][name] for stage in required)
            for name in args.models)
        if not report["complete"]:
            raise RuntimeError("Incomplete benchmark")
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save(output, report)
    print((output / "benchmark.md").read_text(encoding="utf-8"))
    print("Saved results in", output, flush=True)


if __name__ == "__main__":
    main()
