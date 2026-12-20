"""Per-epoch results, matched best/last summaries and a portable results archive."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_sweep(rows, dataset, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [{"pretrained": "Raw", "init": "Init"}.get(r["point"], r["point"] + "%") for r in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    fig.suptitle(f"{dataset}   /   Teacher adaptation sweep", fontsize=15)
    for col, split in enumerate(("seen", "unseen")):
        ax = axes[0, col]
        ax.set_title(split.capitalize() + " retrieval")
        for model, label, color, marker in (
            ("teacher", "Teacher", "#315694", "o"),
            ("student", "Student at best unseen P@K", "#a84218", "s"),
            ("last", "Student at final epoch", "#067667", "^"),
        ):
            y = [100 * r[f"{model}_{split}_mAP"] for r in rows]
            ax.plot(x, y, marker=marker, label=label, color=color, linestyle="--" if model == "last" else "-")
        ax.set_xticks(x, labels)
        ax.set_ylabel(f"mAP@{rows[0]['map_at']} (%)")
        ax.set_xlabel("Teacher state   (Raw = no prompts, Init = untrained prompts)")
        ax.legend(frameon=False, fontsize=9)
        scatter = axes[1, col]
        scatter.set_title(f"{split.capitalize()} performance at selected student epoch")
        for row, label, color in zip(rows, labels, plt.get_cmap("tab10").colors):
            scatter.scatter(100 * row[f"teacher_{split}_mAP"], 100 * row[f"student_{split}_mAP"],
                            c=[color], s=70, marker="D" if label == "Raw" else "o", label=label)
        scatter.set_xlabel(f"Teacher mAP@{rows[0]['map_at']} (%)")
        scatter.set_ylabel(f"Student mAP@{rows[0]['map_at']} (%)")
        scatter.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


class SweepReport:
    def __init__(self, args, plan, evaluation, device):
        self.args = args
        self.plan = plan
        self.training = None
        self.initialization = None
        self.history = []
        self.summary = []
        self.metadata = dict(
            config=vars(args), plan=plan, classes=evaluation.classes, counts=evaluation.counts,
            selection="Highest student unseen P@K, earliest epoch on ties. Both splits use that epoch.",
            hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            torch_version=str(torch.__version__),
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        self.directory = Path(args.output_dir) / f"{args.exp_name or args.dataset}_{stamp}"
        self.directory.mkdir(parents=True)
        self.archive = self.directory.parent / (self.directory.name + ".zip")
        print(f"[Output] {self.directory.resolve()}", flush=True)

    def check_initialization(self, digest, depth):
        if self.initialization is None:
            self.initialization = digest
        if self.initialization != digest:
            raise RuntimeError("Student initialization changed between teacher states")

    def record(self, point, epoch, scores, stats=None):
        row = dict(**self.plan[point], stage="teacher" if epoch == 0 else "student",
                   epoch=epoch, map_at=scores["unseen"]["map_at"], p_at=scores["unseen"]["p_at"],
                   steps=None, lr=None, loss=None, cd=None, cm=None)
        row.update(stats or {})
        for split in ("seen", "unseen"):
            for key in ("mAP", "precision"):
                row[f"{split}_{key}"] = scores[split][key]
        self.history.append(row)
        if epoch == self.args.epochs:
            entries = [r for r in self.history if r["point"] == point]
            students = [r for r in entries if r["stage"] == "student"]
            best = max(students, key=lambda r: r["unseen_precision"])
            result = dict(**self.plan[point], map_at=row["map_at"], p_at=row["p_at"],
                          best_epoch=best["epoch"], last_epoch=epoch)
            selected = [("student", best), ("last", row)]
            if entries[0]["stage"] == "teacher":
                selected.insert(0, ("teacher", entries[0]))
            for prefix, entry in selected:
                for split in ("seen", "unseen"):
                    for key in ("mAP", "precision"):
                        result[f"{prefix}_{split}_{key}"] = entry[f"{split}_{key}"]
            self.summary.append(result)
            print(f"[{point}] selected student epoch {best['epoch']} | "
                  f"unseen mAP@{row['map_at']}={best['unseen_mAP']:.6f} | "
                  f"P@{row['p_at']}={best['unseen_precision']:.6f}", flush=True)
        self.save(complete=False)

    def save(self, complete):
        result = dict(**self.metadata, complete=complete, teacher_training=self.training,
                      student_prompt_sha256=self.initialization,
                      summary=self.summary, history=self.history)
        (self.directory / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        write_csv(self.directory / "history.csv", self.history)
        if self.summary:
            write_csv(self.directory / "summary.csv", self.summary)
        # Keep the last valid archive intact if the runtime is interrupted.
        temp = self.directory / "archive.tmp"
        with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
            for name in ("results.json", "history.csv", "summary.csv", "sweep.png",
                         "comparisons.csv", "comparison.png"):
                path = self.directory / name
                if path.is_file():
                    archive.write(path, arcname=name)
        temp.replace(self.archive)

    def finish(self):
        if [s["point"] for s in self.summary] != list(self.plan):
            raise RuntimeError("Some teacher states are incomplete")
        plot_sweep(self.summary, self.args.dataset, self.directory / "sweep.png")
        self.save(complete=True)
        print(f"[Complete] {self.archive.resolve()}", flush=True)
