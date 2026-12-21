"""One disk-backed RGB array shared by the training and retrieval processes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil

from filelock import FileLock
import numpy as np
from PIL import Image, __version__ as pillow_version
import torch
import torchvision
from tqdm.auto import tqdm

from src.dataset import normal_transform


def _metadata(path):
    s = os.stat(path)
    return f"{path}\0{s.st_size}\0{s.st_mtime_ns}\n".encode()


def _map(pool, function, paths):
    # Bound outstanding work on Python versions where executor.map is eager.
    for offset in range(0, len(paths), 512):
        yield from pool.map(function, paths[offset:offset + 512])


def build_cache(paths, size, directory, workers, progress):
    """Stream resized CHW bytes in path order. Only a complete file is opened for reading."""
    folder = Path(directory)
    folder.mkdir(exist_ok=True, parents=True)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Image cache expects a non-empty list of unique paths")
    row_size = 3 * size * size
    total = len(paths) * row_size
    signature = f"rgb-chw-v1/{size}/{pillow_version}/{torchvision.__version__}"
    digest = hashlib.sha256(signature.encode())
    resize = normal_transform(size).transforms[0]

    def decode(path):
        try:
            with Image.open(path) as image:
                rgb = resize(image.convert("RGB"))
                return np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1).tobytes()
        except Exception as exc:
            raise RuntimeError(f"Failed to cache {path}") from exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for entry in tqdm(_map(pool, _metadata, paths), total=len(paths), desc="Image index",
                          disable=not progress):
            digest.update(entry)
        path = folder / f"sbir-{digest.hexdigest()}.uint8"
        part = path.with_suffix(".part")
        with FileLock(str(path) + ".lock"):
            if path.is_file() and path.stat().st_size == total:
                print(f"[Cache] Reusing {path} ({len(paths):,} images)", flush=True)
                return path
            # A partial write can end mid-image. Recompute that final image.
            start = part.stat().st_size // row_size if part.exists() else 0
            if start > len(paths):
                raise ValueError(f"Oversized partial cache: {part}")
            needed = total - start * row_size
            free = shutil.disk_usage(folder).free
            if free < needed:
                raise OSError(f"Need {needed / 2**30:.2f} GiB free in {folder}, have {free / 2**30:.2f}")
            print(f"[Cache] {len(paths):,} images | {total / 2**30:.2f} GiB | "
                  f"starting at {start:,} | {workers} threads", flush=True)
            with part.open("ab", buffering=4 * 1024**2) as stream:
                stream.truncate(start * row_size)
                for row in tqdm(_map(pool, decode, paths[start:]), initial=start, total=len(paths),
                                desc="Cache RGB", disable=not progress):
                    stream.write(row)
            if part.stat().st_size != total:
                raise OSError(f"Incomplete cache {part}")
            part.replace(path)
    print(f"[Cache] Ready {path}", flush=True)
    return path


class ImageCache:
    def __init__(self, path, paths, size):
        self.path = path
        self.index = {p: i for i, p in enumerate(paths)}
        self.shape = (len(paths), 3, size, size)
        self._map = None

    def __getstate__(self):
        # Spawned workers reopen the file instead of serializing its contents.
        return {**self.__dict__, "_map": None}

    def __getitem__(self, path):
        if self._map is None:
            self._map = np.memmap(self.path, mode="r", dtype=np.uint8, shape=self.shape)
        return torch.from_numpy(self._map[self.index[path]].copy())


def attach_cache(args, train, evaluation):
    paths = train.all_sketches_path + train.all_photo_paths
    for data in evaluation.datasets.values():
        paths.extend(data.paths)
    paths = list(dict.fromkeys(paths))
    path = build_cache(paths, args.max_size, args.image_cache_dir, args.cache_workers, args.progress)
    train.cache = ImageCache(path, paths, args.max_size)
    for data in evaluation.datasets.values():
        data.cache = train.cache


def normalization_table(device):
    """Evaluate the unchanged CPU ToTensor + CLIP transform for all 256 channel values."""
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    image = Image.fromarray(np.repeat(pixels[:, :, None], 3, axis=2))
    return normal_transform(16)(image).reshape(1, 3, 256).to(device)


def to_device(tensor, device, table):
    batch = tensor.to(device, non_blocking=True)
    if batch.dtype != torch.uint8:
        return batch
    # Apply the CPU reference values after transferring only one byte per pixel.
    indices = batch.flatten(2).long()
    return table.expand(len(batch), -1, -1).gather(2, indices).view_as(batch)
