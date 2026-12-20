# Teacher adaptation sweep

Branch `experiment/teacher-adaptation-sweep` uses `python -m src.adaptation_sweep`.
The inherited `src.train` entry point runs the older seen-only experiment.

## Colab

Enable a GPU. The example assumes an existing checkout and the extracted
Sketchy root containing `sketch/` and `photo/`.

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/teacher-adaptation-sweep
!git pull --ff-only origin experiment/teacher-adaptation-sweep
!python -m venv --without-pip --system-site-packages /content/sbir-sweep
!python -m pip --python /content/sbir-sweep install -q -r requirements.txt
```

```python
!/content/sbir-sweep/bin/python -u -m src.adaptation_sweep \
    --root /content/sketchy/Sketchy --dataset sketchy_2 \
    --teacher dfn5b_h14 --backbone ViT-B/32 \
    --points pretrained init 10 25 50 75 100 \
    --teacher_pretrain_epochs 1 --teacher_pretrain_batch_size 64 \
    --teacher_n_ctx_visual 9 --teacher_prompt_depth 12 \
    --teacher_prompt_lr 0.03 --teacher_momentum 0.9 --teacher_weight_decay 0.001 \
    --teacher_prompt_std 0.02 --teacher_prompt_seed 42 --teacher_prompt_gradient_checkpointing \
    --lambda_teacher_retrieval 1.5 --teacher_triplet_margin 0.3 \
    --epochs 5 --batch_size 64 --n_ctx_visual 3 --prompt_depth 12 \
    --lr 0.11 --momentum 0.95 --weight_decay 1e-4 --seed 42 \
    --lambda_domain 2 --lambda_modality 2 --kd_temperature 0.07 \
    --photo_text_kd_temperature 0.15 --sketch_text_kd_temperature 0.02 \
    --test_batch_size 128 --workers 4 --retrieval_chunk_size 64 \
    --output_dir /content/teacher_sweep --progress
```

```python
from pathlib import Path
from zipfile import ZipFile
from google.colab import files
import json, pandas as pd

archive = max(Path("/content/teacher_sweep").glob("*.zip"), key=lambda p: p.stat().st_mtime)
with ZipFile(archive) as z:
    report = json.loads(z.read("results.json"))
    print("Complete", report["complete"], "Points", report["config"]["points"])
    if report["summary"]:
        display(pd.DataFrame(report["summary"])[[
            "point", "step", "sgd_updates", "teacher_seen_mAP", "teacher_unseen_mAP",
            "best_epoch", "student_seen_mAP", "student_unseen_mAP", "last_unseen_mAP"
        ]])
files.download(str(archive))
```

## Protocol

Adapt the frozen DFN5B ViT-H/14 backbone once using sketch-to-photo
batch-hard triplets. Only teacher visual prompts train. Copy prompt states
into RAM after the indicated minibatches. The frozen backbone and fixed
text encoder are shared across all states.

| Point | Batch on Sketchy-2 | Teacher visual prompts |
| --- | ---: | --- |
| pretrained | 0 | Bypassed, original image encoder |
| init | 0 | Random, before any updates |
| 10 | 90 | After 10% of the epoch |
| 25 | 225 | After 25% |
| 50 | 450 | After 50% |
| 75 | 674 | After 75% |
| 100 | 899 | After the entire epoch |

Fractions refer to full minibatches rounded to the nearest batch. The report
also records actual SGD updates, single-class skips and AMP skips.
The default run trains seven students, five epochs each. At each point it
restarts the original OpenAI ViT-B/32, student prompts, optimizer, schedule,
sampler and seed. A digest checks prompt initialization. Teacher features
for all seen photos and sketches are gathered by the actual sampled indices.
Both CD and CM use the same symmetric KL implementation as the base branch.

At each point the teacher and each student epoch are evaluated on all seen
queries against seen photos and all unseen queries against unseen photos.
The default Sketchy-2 metrics are mAP@200 and P@200, averaged over queries.
**The highest unseen P@200 selects the student epoch**, with the earliest
epoch retained on ties. Both seen and unseen metrics come from that same
epoch. Report this use of unseen labels when describing the experiment.
Final-epoch scores are also included for a selection-free comparison.

## Files

The timestamped ZIP is refreshed after every evaluation. Values are fractions.
The archive contains the following reports.

- `summary.csv` gives one row per completed point. The student columns refer
  to the selected epoch and the last columns refer to the final epoch.
- `history.csv` contains teacher and student metrics at each point. Teacher
  rows use epoch 0 and the step column identifies their adaptation state.
  A full run produces 42 rows.
- `results.json` includes the run configuration, split counts, plan, training
  statistics, history, summary and completion flag.
- `sweep.png` shows performance across teacher states and student mAP
  versus teacher mAP, separately for seen and unseen classes.

No checkpoint or feature files are written. Backbone weights may be downloaded
by CLIP libraries. If interrupted, download the partial ZIP before the Colab
session is lost. Use e.g. `--points 50 75 100` for the remaining points. This
replays the teacher trajectory from the start and creates a separate archive.
Preserve the original seed and other settings across partial runs.

Run offline tests with `python -m unittest discover -s tests -v`.
