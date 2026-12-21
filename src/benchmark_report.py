"""Hardware, protocol and incremental results for a single benchmark invocation."""
import csv
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess

import torch

LABELS = {
    "clipat": "CLIP-AT",
    "seco": "SeCo-SBIR",
    "dfn5b_h14": "Teacher ViT-H/14",
    "clip_b32": "KD-SBIR ViT-B/32",
    "tinyclip_61m": "KD-SBIR TinyCLIP-61M",
    "seco_cached": "SeCo-SBIR (cached prompts)",
}
HEADERS = ("Model", "Params (M)", "GFLOPs", "GPU ms", "CPU ms", "E2E P50", "E2E P95")


def _command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL,
                                       timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    packages = {}
    for name in ("torch", "torchvision", "open-clip-torch", "transformers", "timm",
                 "huggingface-hub", "Pillow", "numpy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    elif os.name == "nt":
        cpu = _command("powershell", "-NoProfile", "-Command",
                       "(Get-CimInstance Win32_Processor).Name") or cpu
    info = dict(
        python=platform.python_version(), platform=platform.platform(), packages=packages,
        cpu=cpu, logical_cpus=os.cpu_count(), cpu_threads=torch.get_num_threads(),
        cpu_interop_threads=torch.get_num_interop_threads(),
        affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        gpu=None, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        source_commit=_command("git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"),
    )
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_index=0, vram_gib=round(props.total_memory / 2**30, 2),
                    capability=f"{props.major}.{props.minor}",
                    nvidia_smi=_command("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"))
    return info


def device_lines(env, cfg):
    counts = []
    if "cuda" in cfg["devices"] and not cfg.get("e2e_only"):
        counts.append(f"GPU encoder {cfg['gpu_iterations']}")
    if "cpu" in cfg["devices"] and not cfg.get("e2e_only"):
        counts.append(f"CPU encoder {cfg['cpu_iterations']}")
    counts.append(f"E2E {cfg['e2e_iterations']} queries")
    return [
        f"GPU {env['gpu']} | {env.get('vram_gib', '-')} GiB | {cfg['gpu_precision']} | "
        f"CUDA {env['cuda']} | cuDNN {env['cudnn']}",
        f"NVIDIA device, driver, memory | {env.get('nvidia_smi', 'unavailable')}",
        f"CPU {env['cpu']} | {env['cpu_threads']} threads | {cfg['cpu_precision']}",
        f"PyTorch {env['packages']['torch']} | Python {env['python']} | {env['platform']}",
        f"Batch 1 | E2E {cfg['e2e_device']} | {cfg['warmup']} warm-up per stage | all times in ms",
        "Measured | " + " | ".join(counts),
    ]


def table(report):
    rows = []
    for key, label in LABELS.items():
        if key not in report["models"]:
            continue
        info = report["models"][key]
        numbers = [info["parameters"]["query_parameters"] / 1e6, info["flops"]["total"] / 1e9]
        numbers.extend(info.get(stage, {}).get(statistic) for stage, statistic in (
            ("cuda", "p50_ms"), ("cpu", "p50_ms"), ("e2e", "p50_ms"), ("e2e", "p95_ms")))
        rows.append([label, *["" if x is None else f"{x:.3f}" for x in numbers]])
    return rows


def save(output, report):
    def atomic_text(name, body):
        path = output / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(path)

    atomic_text("summary.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = table(report)
    headers = list(HEADERS)
    cfg = report["config"]
    synthetic = cfg.get("synthetic_gallery", False)
    kind = "synthetic vectors" if synthetic else "real photo embeddings"
    if cfg.get("e2e_only"):
        headers = [headers[0], *headers[-2:]]
        rows = [[row[0], *row[-2:]] for row in rows]
    if synthetic or cfg.get("e2e_only"):
        headers += ["Gallery", "E2E device"]
        rows = [row + [kind, cfg["e2e_device"]] for row in rows]
    with (output / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([headers, *rows])
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "stage", "device", "sample", "query", "ms"])
        for key, info in report["models"].items():
            for stage in ("cuda", "cpu", "e2e"):
                for i, value in enumerate(info.get(stage, {}).get("samples_ms", [])):
                    e2e = stage == "e2e"
                    device = report["config"]["e2e_device"] if e2e else stage
                    path = report["protocol"]["measured_paths"][i] if e2e else ""
                    stage_name = ("e2e_synthetic" if synthetic else "e2e") if e2e else "encoder"
                    writer.writerow([key, stage_name, device, i, path, value])
    state = "Complete" if report["complete"] else "Partial"
    lines = [f"# Sketchy-Ext-2 inference | {state}", ""]
    lines.extend("- " + line for line in device_lines(report["environment"], report["config"]))
    lines.extend([f"- {report['protocol']['gallery_size']} {kind}, cosine top-200",
                  "- Timing only. See summary.json for prompt and weight sources.", ""])
    for row in (headers, ["---"] + ["---:"] * (len(headers) - 1), *rows):
        lines.append("| " + " | ".join(row) + " |")
    if synthetic:
        lines.append("\nSynthetic gallery timing only. Retrieved IDs do not correspond to real photos.")
    if not cfg.get("e2e_only"):
        lines.append("\nEncoder columns show median latency with the input on the device.")
    lines.extend(["",
                  "E2E includes opening and decoding a sketch, preprocessing, transfer, encoding, "
                  "search and returning scores and indices to the CPU. Gallery creation is separate.",
                  "SeCo-SBIR includes text inference over the seen classes. The cached variant "
                  "precomputes static prompts and omits unused class logits."])
    atomic_text("benchmark.md", "\n".join(lines) + "\n")
