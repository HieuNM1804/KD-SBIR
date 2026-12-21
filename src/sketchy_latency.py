"""Single-query, synchronized timing and a common Sketchy-Ext-2 photo gallery."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import statistics
import time

from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data_config import UNSEEN_CLASSES
from src.dataset import load_image, normal_transform

TOP_K = 200
REFERENCE_GALLERY_SIZE = 12552
IMAGE_SIZE = 224


def preprocessing(baseline):
    if not baseline:
        return normal_transform(IMAGE_SIZE)
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@dataclass
class Protocol:
    root: Path
    seen: list
    photos: list
    warmup: list
    queries: list
    sketch_count: int
    synthetic: bool = False

    def manifest(self):
        relative = lambda paths: [p.relative_to(self.root).as_posix() for p in paths]
        gallery = relative(self.photos)
        return dict(
            split="sketchy_2", seen_classes=self.seen,
            unseen_classes=UNSEEN_CLASSES["sketchy_2"], unseen_sketch_count=self.sketch_count,
            gallery_type="synthetic" if self.synthetic else "real",
            gallery_size=REFERENCE_GALLERY_SIZE if self.synthetic else len(gallery),
            gallery_paths=gallery,
            gallery_paths_sha256=None if self.synthetic else hashlib.sha256("\n".join(gallery).encode()).hexdigest(),
            warmup_paths=relative(self.warmup), measured_paths=relative(self.queries),
            top_k=TOP_K, search="cosine on resident FP32 vectors, sorted top-200",
        )


def make_protocol(root, warmup=30, iterations=100, seed=42, *, synthetic=False):
    root = Path(root)
    unseen = UNSEEN_CLASSES["sketchy_2"]
    seen = sorted(p.name for p in (root / "sketch").iterdir()
                  if p.is_dir() and not p.name.startswith(".") and p.name not in unseen)
    if len(seen) != 104:
        raise ValueError(f"SeCo expects 104 seen Sketchy-2 classes, found {len(seen)} under {root}")
    extensions = Image.registered_extensions()

    def paths(modality):
        result = []
        for category in unseen:
            directory = root / modality / category
            files = sorted(p for p in directory.iterdir() if p.is_file()
                           and not p.name.startswith(".") and p.suffix.lower() in extensions)
            if not files:
                raise FileNotFoundError(f"Missing {modality} images: {directory}")
            result.extend(files)
        return result

    photos = [] if synthetic else paths("photo")
    sketches = paths("sketch")
    if not synthetic and len(photos) < TOP_K:
        raise ValueError(f"Only {len(photos)} gallery photos for top-{TOP_K}")
    if warmup + iterations > len(sketches):
        raise ValueError("Not enough distinct sketches for warm-up and measured queries")
    chosen = random.Random(seed).sample(sketches, warmup + iterations)
    return Protocol(root, seen, photos, chosen[:warmup], chosen[warmup:], len(sketches), synthetic)


class GalleryPhotos(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_image(self.paths[i], IMAGE_SIZE))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def statistics_ms(samples):
    ordered = sorted(samples)
    position = .95 * (len(ordered) - 1)
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return dict(p50_ms=statistics.median(samples),
                p95_ms=ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo]),
                mean_ms=statistics.mean(samples), samples_ms=samples)


def validate(features):
    if (not torch.isfinite(features).all() or (features.float().norm(dim=-1) == 0).any()):
        raise ValueError("Nonfinite or zero feature encountered")


@torch.inference_mode()
def synthetic_gallery(dim, device, seed):
    """Same FP32 bank for every encoder of a given width, independent of model RNG."""
    start = time.perf_counter()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    vectors = torch.randn(REFERENCE_GALLERY_SIZE, dim, generator=rng, device="cpu", dtype=torch.float32)
    gallery = F.normalize(vectors, dim=1).contiguous()
    fingerprint = hashlib.sha256(memoryview(gallery.numpy())).hexdigest()
    gallery = gallery.to(device)
    sync(gallery.device)
    return gallery, time.perf_counter() - start, fingerprint


@torch.inference_mode()
def build_gallery(model, photos, transform, device, dtype, batch_size, workers):
    """Encode every target photo in manifest order once, outside the query timer."""
    loader = DataLoader(GalleryPhotos(photos, transform), batch_size=batch_size,
                        shuffle=False, drop_last=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    sync(device)
    start = time.perf_counter()
    chunks = []
    for i, batch in enumerate(loader, 1):
        images = batch.to(device=device, dtype=dtype, non_blocking=True)
        chunks.append(model(images, "photo").float())
        if i % 50 == 0 or i == len(loader):
            print(f"  Gallery batches {i}/{len(loader)}", flush=True)
    gallery = torch.cat(chunks)
    if gallery.shape[0] != len(photos):
        raise ValueError("Gallery does not cover the protocol manifest")
    validate(gallery)
    gallery = F.normalize(gallery, dim=-1).contiguous()
    sync(device)
    return gallery, time.perf_counter() - start


def retrieve(path, model, transform, gallery, dtype):
    """Time from opening the sketch through the sorted scores and row IDs on host."""
    sketch = transform(load_image(path, IMAGE_SIZE)).unsqueeze(0)
    sketch = sketch.to(device=gallery.device, dtype=dtype)
    query = F.normalize(model(sketch, "sketch").float(), dim=-1)
    scores, indices = (query @ gallery.T).topk(TOP_K, dim=-1, sorted=True)
    return scores.cpu(), indices.cpu()


@torch.inference_mode()
def time_calls(fn, warmup, measured, device, *, search=False):
    for item in warmup:
        fn(item)
    sync(device)
    samples = []
    for i, item in enumerate(measured, 1):
        sync(device)
        start = time.perf_counter_ns()
        result = fn(item)
        sync(device)
        samples.append((time.perf_counter_ns() - start) / 1e6)
        if search:
            values, ids = result
            if (ids.shape != (1, TOP_K) or ids.device.type != "cpu"
                    or not torch.isfinite(values).all()):
                raise ValueError("Invalid end-to-end retrieval result")
        if i % 25 == 0:
            print(f"  {i}/{len(measured)} samples", flush=True)
    return statistics_ms(samples)


@torch.inference_mode()
def measure_encoder(model, images, warmup, iterations):
    validate(model(images, "sketch"))
    return time_calls(lambda _: model(images, "sketch"), range(warmup), range(iterations),
                      images.device)


@torch.inference_mode()
def measure_e2e(model, protocol, transform, gallery, dtype):
    # Prime the same files for every method. Every timed query still opens,
    # reads and decodes its image. No pixels or sketch features are cached.
    for path in protocol.warmup + protocol.queries:
        path.read_bytes()
    return time_calls(lambda path: retrieve(path, model, transform, gallery, dtype),
                      protocol.warmup, protocol.queries, gallery.device, search=True)


@torch.inference_mode()
def profile_flops(model, images, expected):
    """Unfuse attention only in this extra pass, never in a timed sample."""
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.utils.flop_counter import FlopCounterMode

    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
            model(images, "sketch")
        operations = {str(op): int(count) for op, count in counter.get_flop_counts()["Global"].items()}
        total = int(counter.get_total_flops())
        if abs(total - expected) / expected > .001:
            raise RuntimeError(f"FLOP coverage failed: analytical={expected}, profile={total}, {operations}")
        return dict(total=total, operations=operations)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
