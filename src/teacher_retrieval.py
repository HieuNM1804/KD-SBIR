"""Full seen-set retrieval before distillation and after each student epoch."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from src.teachers import TEACHERS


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
        totals[1] += hits[:, :p_k].sum() / p_k
    if not valid:
        raise ValueError("Invalid query features")
    mean_ap, precision = (totals / len(queries)).tolist()
    return {"mAP": mean_ap, "map_at": ap_k or "all", "precision": precision, "p_at": p_k}


class SeenReport:
    def __init__(self, args, dataset):
        self.args = args
        self.classes = dataset.all_categories
        self.rows = []
        self.directory = Path(args.output_dir) / (
            (args.exp_name or f"{args.dataset}_{args.teacher}") + "_" +
            datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        )
        self.directory.mkdir(parents=True, exist_ok=False)
        print(f"[Results] {self.directory.resolve()}", flush=True)

        def labels(paths):
            return torch.tensor([dataset.category_to_label[Path(path).parent.name] for path in paths])

        self.sketch_labels = labels(dataset.all_sketches_path)
        self.photo_labels = labels(dataset.all_photo_paths)

    def record(self, stage, epoch, sketches, photos, device, training=None):
        args = self.args
        scores = retrieval_metrics(
            sketches, photos.to(device), self.sketch_labels, self.photo_labels,
            args.dataset, args.retrieval_chunk_size, args.progress,
        )
        row = dict(dataset=args.dataset, teacher=args.teacher, student=args.backbone,
                   stage=stage, split="seen", epoch=epoch, classes=len(self.classes),
                   sketches=len(sketches), photos=len(photos), **scores)
        self.rows.append(row)
        if training is not None:
            self.teacher_training = training
        self.write()
        print(f"[{stage.capitalize()} seen] epoch={epoch} | "
              f"mAP@{scores['map_at']}={scores['mAP']:.6f} | "
              f"P@{scores['p_at']}={scores['precision']:.6f} | "
              f"sketches={len(sketches):,}, photos={len(photos):,}", flush=True)

    def write(self):
        report = dict(
            config=vars(self.args), teacher_spec=TEACHERS[self.args.teacher]._asdict(),
            seen_classes=self.classes, teacher_training=self.teacher_training, metrics=self.rows,
            complete=len(self.rows) == self.args.epochs + 1,
        )
        target = self.directory / "metrics.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(target)
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        tmp.replace(self.directory / "metrics.csv")
