"""Shared conventional ZS-SBIR protocol from main (741ea27)."""
from types import SimpleNamespace
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchmetrics.functional.retrieval import retrieval_average_precision, retrieval_precision
from tqdm.auto import tqdm

from src.data_config import UNSEEN_CLASSES
from src.dataset import ValidDataset


DATASET_ROOTS = {
    "sketchy_1": "/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy",
    "sketchy_2": "/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy",
    "tuberlin": "/kaggle/input/datasets/b20dccn616nguynhutun/tuberlin",
    "quickdraw": "/kaggle/input/datasets/b20dccn616nguynhutun/quickdraw",
}


def _retrieval_metrics(
    query_features,
    gallery_features,
    query_labels,
    gallery_labels,
    dataset,
):
    query_labels = query_labels.cpu()
    gallery_labels = gallery_labels.cpu()
    ap = torch.zeros(len(query_features))
    precision_at_k = torch.zeros(len(query_features))
    if dataset == "sketchy_2":
        map_k = 200
        p_k = 200
    else:
        map_k = 0
        p_k = 200 if dataset == "quickdraw" else 100

    for index, query_feature in enumerate(query_features):
        cosine = F.cosine_similarity(
            query_feature.unsqueeze(0), gallery_features
        ).cpu()
        score = ((cosine + 1.0) * 0.5).clamp(
            min=torch.finfo(cosine.dtype).eps,
            max=1.0,
        )
        target = gallery_labels.eq(query_labels[index])
        if map_k:
            ap[index] = retrieval_average_precision(
                score,
                target,
                top_k=min(map_k, len(gallery_features)),
            )
        else:
            ap[index] = retrieval_average_precision(score, target)
        precision_at_k[index] = retrieval_precision(
            score,
            target,
            top_k=p_k,
        )

    return ap.mean(), precision_at_k.mean(), map_k, p_k


def validation_loaders(root, dataset, batch_size, workers, device):
    args = SimpleNamespace(root=str(root), dataset=dataset, max_size=224)
    loaders = []
    for mode in ("sketch", "photo"):
        data = ValidDataset(args, mode=mode)
        present = {Path(p).parent.name for p in data.paths if Path(p).is_file()}
        missing = set(UNSEEN_CLASSES[dataset]) - present
        if missing:
            raise ValueError(f"Missing or empty {mode} classes under {root}: {sorted(missing)}")
        loaders.append(DataLoader(data, batch_size=batch_size, num_workers=workers,
                                  shuffle=False, pin_memory=device.type == "cuda"))
    return loaders


@torch.inference_mode()
def evaluate(encode, loaders, dataset, device):
    def collect(loader, mode):
        features, labels = [], []
        for images, y in tqdm(loader, desc=mode, leave=False):
            f = encode(images.to(device, non_blocking=True), mode).float().cpu()
            if not torch.isfinite(f).all() or (f.norm(dim=1) == 0).any():
                raise ValueError(f"Invalid {mode} features")
            features.append(f)
            labels.append(y)
        return torch.cat(features), torch.cat(labels)

    queries, query_labels = collect(loaders[0], "sketch")
    gallery, gallery_labels = collect(loaders[1], "photo")
    ap, precision, map_k, p_k = _retrieval_metrics(
        queries, gallery, query_labels, gallery_labels, dataset
    )
    return dict(dataset=dataset, queries=len(queries), gallery=len(gallery),
                map_k=map_k or "all", p_k=p_k, mAP=ap.item(), precision=precision.item())


def format_scores(row):
    return (f"mAP@{row['map_k']}={row['mAP']:.4%} "
            f"P@{row['p_k']}={row['precision']:.4%}")
