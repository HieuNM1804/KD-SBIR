"""Write per-pair results and one three-panel matrix figure per metric."""
import csv
import json
from statistics import fmean

import numpy as np


LABELS = {
    "dfn5b_h14": "DFN5B H/14", "dfn2b_l14": "DFN2B L/14", "laion_h14": "LAION H/14",
    "metaclip_l14": "MetaCLIP L/14", "openai_l14": "OpenAI L/14", "openai_b32": "OpenAI B/32",
}
TITLES = {"sketch_photo": "Sketch → photo", "sketch_text": "Sketch → text",
          "photo_text": "Photo → text"}


def jsd_summary(rows, branches):
    """Average the per-pair means within each branch."""
    result = []
    for branch in branches:
        pairs = [row for row in rows if row["branch"] == branch]
        means = {key: fmean(row[key] for row in pairs)
                 for key in ("jsd_bits", "jsd_shuffled_bits", "jsd_delta_bits")}
        result.append(dict(branch=branch, pairs=len(pairs), **means))
    return result


def save(out, report):
    temp = out / "summary.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(out / "summary.json")
    for name, rows in (("pairs", report["comparisons"]), ("jsd_summary", report.get("jsd_summary"))):
        if not rows:
            continue
        with (out / f"{name}.tmp").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (out / f"{name}.tmp").replace(out / f"{name}.csv")


def matrix(teachers, rows, branch, metric):
    result = np.full((len(teachers), len(teachers)), np.nan)
    for row in rows:
        if row["branch"] != branch or row[metric] is None:
            continue
        i, j = teachers.index(row["teacher_a"]), teachers.index(row["teacher_b"])
        result[i, j] = result[j, i] = row[metric]
    return result


def heatmaps(out, report, branches):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = report["config"]
    teachers = cfg["teachers"]
    names = [LABELS[key] for key in teachers]
    metrics = {"jsd_bits": "Jensen–Shannon divergence (bits)  ↓",
               "spearman": "Spearman rank correlation  ↑"}
    if cfg.get("shuffled_jsd"):
        metrics["jsd_shuffled_bits"] = "Expected JSD after shuffling negatives (bits)"
    metrics.update({f"top_{k}": f"Top-{k} agreement  ↑" for k in cfg["top_k"]})
    for metric, title in metrics.items():
        fig, axes = plt.subplots(1, 3, figsize=(16, 6.6), layout="constrained")
        fig.suptitle(f"{title}     •     {cfg['dataset']}     •     {report['plan']['rows']:,} rows",
                     fontsize=16, weight="bold")
        palette = {"jsd_bits": "Blues", "jsd_shuffled_bits": "Blues", "spearman": "RdBu"}.get(metric, "YlGnBu")
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("#eef1f4")
        for ax, branch in zip(axes, branches):
            values = matrix(teachers, report["comparisons"], branch, metric)
            im = ax.imshow(values, cmap=cmap, vmin=-1 if metric == "spearman" else 0, vmax=1)
            ax.set_title(TITLES[branch], pad=12, fontsize=13)
            ax.set_xticks(range(len(names)), labels=names, rotation=36, ha="right")
            ax.set_yticks(range(len(names)), labels=names)
            ax.tick_params(length=0, labelsize=9)
            for edge in ax.spines.values():
                edge.set_visible(False)
            for (i, j), value in np.ndenumerate(values):
                label = "—" if i == j else ("NA" if np.isnan(value) else f"{value:.3f}")
                r, g, b, _ = cmap(im.norm(value))
                color = "white" if 0.21*r + 0.72*g + 0.07*b < 0.51 else "#172635"
                ax.text(j, i, label, ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(im, ax=axes, shrink=.66, pad=.02)
        fig.savefig(out / f"heatmap_{metric}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
