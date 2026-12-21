# Prompt depth and supervision

[Open this experiment in Colab](https://colab.research.google.com/github/HieuNM1804/KD-SBIR/blob/experiment/prompt-depth-supervision/colab/depth_supervision.ipynb)

Train one-hot and KD students at depths 3, 6, 9 and 12, plus a
multi-positive control at depth 12. Each depth uses 3 tokens per layer
in independent photo and sketch prompt banks. Matched runs use the
same initialization, batches, temperatures, optimizer and schedule.

- **One-hot** uses cross-entropy with the paired photo position as the sole
  CD target, even if other photos in the minibatch have the same class.
- **Multi-positive** averages negative log probabilities over every same-class
  photo position in a row, then over sketches.
- Both direct methods use class cross-entropy over all seen classes for
  photo-text and sketch-text. Direct runs receive no teacher features.
- **KD** uses the adaptation sweep's symmetric KL for CD and both CM terms.
  The comparison includes the change from cross-entropy to symmetric KL.

Use the explicit run names to select depths. A subset containing only direct
runs skips loading and adapting DFN5B entirely.

## Kaggle with two GPUs, direct training only

Use [the Kaggle notebook](kaggle/direct_depth.ipynb) with the T4 x2 runtime.
From an existing checkout of this branch with the environment installed:

```python
%cd /kaggle/working/KD-SBIR
ROOT = "/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy"
OUTPUT = "/kaggle/working/direct_depth_fast"
CACHE = "/kaggle/temp/sketchy_rgb"

!/kaggle/working/sbir-env/bin/python -u -m src.depth_supervision \
    --root "{ROOT}" --dataset sketchy_2 \
    --runs onehot_3 onehot_6 onehot_9 onehot_12 \
    --gpus 2 --image_cache_dir "{CACHE}" --cache_workers 16 --skip_seen_eval \
    --epochs 5 --batch_size 64 --test_batch_size 128 --workers 2 \
    --n_ctx_visual 3 --lr 0.11 --momentum 0.95 --weight_decay 1e-4 \
    --lambda_domain 2 --lambda_modality 2 --kd_temperature 0.07 \
    --photo_text_kd_temperature 0.15 --sketch_text_kd_temperature 0.02 \
    --retrieval_chunk_size 64 --seed 42 --output_dir "{OUTPUT}" --progress
```

- The first pass builds one shared disk cache with the same PIL RGB conversion
  and resize as training. It needs about 21.84 GiB for 155,778 Sketchy images.
  A partial build continues at the last complete image. Paths, file sizes,
  modification times, resolution and library versions identify the cache.
  Use a new cache directory if replacing files without changing that metadata.
  Cache files stay outside the results ZIP. Local temporary storage may disappear
  when the session ends.
- GPU 0 runs depths 3 and 12. GPU 1 runs 6 and 9. Each uses its own SGD,
  seed, sampler and batch of 64. A single parent writes the combined ZIP
  after every epoch. Use `--gpus 1` for sequential training.
- `--skip_seen_eval` leaves all training pairs intact. It omits seen
  encoding, retrieval and metric columns. Only unseen sketches and photos
  are evaluated, with both selected and final scores kept. Removing this
  flag restores full seen evaluation.
- Each listed run starts from scratch. If interrupted, retain the partial ZIP
  and use `--runs` with just the unfinished names. The notebook trains no KD
  or multi-positive models. The general Colab example below runs all nine.

## Colab

Use a GPU runtime with Sketchy extracted under `/content/sketchy/Sketchy`. Use a separate runtime if another experiment is still running.

```python
from pathlib import Path
import subprocess

repo = Path("/content/KD-SBIR")
branch = "experiment/prompt-depth-supervision"
if not (repo / ".git").is_dir():
    subprocess.run(["git", "clone", "https://github.com/HieuNM1804/KD-SBIR.git", str(repo)], check=True)
%cd /content/KD-SBIR
for cmd in [["fetch", "origin"], ["switch", branch], ["pull", "--ff-only", "origin", branch]]:
    subprocess.run(["git", *cmd], check=True)
!python -m venv --without-pip --system-site-packages /content/sbir-sweep
!python -m pip --python /content/sbir-sweep install -q -r requirements.txt
```

```python
DATASET = "sketchy_2"
ROOT = "/content/sketchy/Sketchy"
SEED = 42
OUTPUT = "/content/depth_supervision"

!/content/sbir-sweep/bin/python -u -m src.depth_supervision \
    --root "{ROOT}" --dataset {DATASET} --teacher dfn5b_h14 --backbone ViT-B/32 \
    --runs onehot_3 kd_3 onehot_6 kd_6 onehot_9 kd_9 onehot_12 kd_12 multi_12 \
    --teacher_pretrain_epochs 1 --teacher_pretrain_batch_size 64 \
    --teacher_n_ctx_visual 9 --teacher_prompt_depth 12 --teacher_prompt_std 0.02 \
    --teacher_prompt_lr 0.03 --teacher_prompt_seed 42 --teacher_prompt_gradient_checkpointing \
    --teacher_momentum 0.9 --teacher_weight_decay 0.001 \
    --lambda_teacher_retrieval 1.5 --teacher_triplet_margin 0.3 \
    --epochs 5 --batch_size 64 --n_ctx_visual 3 \
    --lr 0.11 --momentum 0.95 --weight_decay 1e-4 --seed {SEED} \
    --lambda_domain 2 --lambda_modality 2 --kd_temperature 0.07 \
    --photo_text_kd_temperature 0.15 --sketch_text_kd_temperature 0.02 \
    --test_batch_size 128 --workers 4 --retrieval_chunk_size 64 \
    --output_dir "{OUTPUT}" --progress
```

```python
from pathlib import Path
from zipfile import ZipFile
from google.colab import files
from IPython.display import Image, display
import json, pandas as pd

archive = max(Path(OUTPUT).glob("*.zip"), key=lambda p: p.stat().st_mtime)
print(archive)
with ZipFile(archive) as z:
    result = json.loads(z.read("results.json"))
    print("Complete", result["complete"], "Requested", list(result["plan"]))
    if result["summary"]:
        display(pd.DataFrame(result["summary"])[[
            "point", "depth", "best_epoch", "student_seen_mAP", "student_unseen_mAP",
            "student_unseen_precision", "last_unseen_mAP", "last_unseen_precision"
        ]])
    if result["comparisons"]:
        display(pd.DataFrame(result["comparisons"]).round(3))
    if "comparison.png" in z.namelist():
        display(Image(data=z.read("comparison.png")))
files.download(str(archive))
```

## Reading the results

Both encoders are frozen. The default experiment adapts DFN5B ViT-H/14
once for one epoch with batch-hard triplets and reuses the same in-memory
seen features across KD runs. Each student restarts the seed, original
ViT-B/32 weights, optimizer, schedule and sampler. Initial prompt hashes
are verified within each depth. Every epoch evaluates full seen and unseen
galleries separately. **Unseen P@K selects the epoch**, with ties going to
the first maximum. The same selected epoch supplies both splits.
Use final-epoch scores for a comparison independent of this selection.

The timestamped ZIP refreshes after each student epoch and on completion.
It contains results only. Original model downloads may be cached by the libraries.

- `history.csv` records every student epoch. `summary.csv` reports selected
  and last metrics as fractions for each completed student.
- `comparisons.csv` gives KD minus each direct method at matching depth
  in percentage points. It appears when both runs of a pair have finished.
- `results.json` includes split counts, teacher scores where used, configuration,
  per-depth initialization hashes, all results and a completion flag.
- `comparison.png` plots selected and final student mAP after all requested runs.

For a partial rerun use `--runs onehot_12 kd_12 multi_12`.
Teacher adaptation is replayed for KD. Preserve the earlier ZIP when combining
subsets and keep the same seed and settings.

Run offline tests with `python -m unittest discover -s tests -v`.
