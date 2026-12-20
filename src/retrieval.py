"""Full-gallery retrieval for seen and unseen classes."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm


@torch.inference_mode()
def retrieval_metrics(queries, photos, query_labels, photo_labels, dataset, chunk_size, progress=False):
    """Match the AP and precision cutoffs of selectable-teacher.

    Like TorchMetrics, AP@200 averages precision over relevant hits *within*
    the cutoff. Full AP ranks every gallery item. No query is dropped.
    """
    if chunk_size < 1 or not len(queries) or not len(photos):
        raise ValueError("Retrieval requires queries, photos and a positive chunk size")
    if len(queries) != len(query_labels) or len(photos) != len(photo_labels):
        raise ValueError("Features and labels have different lengths")
    ap_k = 200 if dataset == "sketchy_2" else None
    p_k = 200 if dataset in ("sketchy_2", "quickdraw") else 100
    rank_count = min(ap_k or len(photos), len(photos))
    device = photos.device
    query_labels = query_labels.to(device)
    photo_labels = photo_labels.to(device)
    ranks = torch.arange(1, rank_count + 1, device=device, dtype=torch.float32)
    gallery = F.normalize(photos.float(), dim=1)
    if not torch.isfinite(gallery).all() or (gallery.norm(dim=1) == 0).any():
        raise ValueError("Invalid gallery features")
    valid = torch.tensor(True, device=device)
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for start in tqdm(range(0, len(queries), chunk_size), desc="Retrieval", disable=not progress):
        end = start + chunk_size
        q = F.normalize(queries[start:end].to(device).float(), dim=1)
        valid &= torch.isfinite(q).all() & (q.norm(dim=1) > 0).all()
        scores = ((q @ gallery.T + 1) * 0.5).clamp_(torch.finfo(torch.float32).eps, 1)
        indices = scores.topk(rank_count, sorted=True).indices
        hits = photo_labels[indices].eq(query_labels[start:end, None])
        cumulative = hits.cumsum(1, dtype=torch.int32)
        precision = cumulative / ranks
        ap = (precision * hits).sum(1) / cumulative[:, -1].clamp_min(1)
        totals[0] += ap.double().sum()
        totals[1] += hits[:, :p_k].sum() / min(p_k, len(photos))
    if not valid:
        raise ValueError("Invalid query features")
    mean_ap, precision = (totals / len(queries)).tolist()
    return {"mAP": mean_ap, "map_at": ap_k or "all", "precision": precision, "p_at": p_k}


class Report:
    """Write both splits at every epoch and track the first maximum unseen P@K."""

    def __init__(self, args, seen, unseen, validation):
        self.args = args
        self.rows = []
        self.best = {}
        self.classes = {"seen": seen, "unseen": unseen}
        self.counts = {
            split: dict(classes=len(self.classes[split]), sketches=len(loaders["sketch"].dataset),
                        photos=len(loaders["photo"].dataset))
            for split, loaders in validation.items()
        }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        self.directory = Path(args.output_dir) / f"{args.exp_name or args.dataset}_{stamp}"
        self.directory.mkdir(parents=True)
        print(f"[Results] {self.directory.resolve()}", flush=True)

    def record(self, stage, epoch, training, seen, unseen):
        improved = stage not in self.best or unseen["precision"] > self.best[stage]["precision"]
        if improved:
            self.best[stage] = dict(epoch=epoch, **unseen)
        for split, scores in (("seen", seen), ("unseen", unseen)):
            self.rows.append(dict(dataset=self.args.dataset, stage=stage, epoch=epoch, split=split,
                                  **self.counts[split], **scores, **training))
        print(f"[{stage.capitalize()} best unseen] epoch={self.best[stage]['epoch']} | "
              f"P@{unseen['p_at']}={self.best[stage]['precision']:.6f}", flush=True)
        report = dict(config=vars(self.args), classes=self.classes,
                      selection="Highest unseen P@K, earliest epoch on ties",
                      best_unseen=self.best, metrics=self.rows,
                      complete=stage == "student" and epoch == self.args.epochs)
        temp = self.directory / "metrics.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(self.directory / "metrics.json")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        temp.replace(self.directory / "metrics.csv")
        return improved
