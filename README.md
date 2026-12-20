# Negative probability controls

[Open this experiment in Colab](https://colab.research.google.com/github/HieuNM1804/KD-SBIR/blob/experiment/kd-negative-controls/colab/negative_controls.ipynb)

Train three ViT-B/32 students from the same starting point. All three
use the original symmetric KL on sketch-to-photo, sketch-to-text and
photo-to-text distributions. Only the teacher targets change.

- **Original** uses the unchanged KD objective from the adaptation sweep.
- **Uniform** preserves each positive probability and distributes the remaining
  probability mass evenly over negatives. Entropy may change.
- **Shuffled** preserves the whole probability multiset and entropy. It randomly
  permutes the negative assignments within each row on each training step.
  A dedicated random generator uses seed 42, independently of the sampler.

CD fixes every same-class photo slot, including repeated photos. Both CM terms
fix the ground-truth class among all seen categories. With fewer than two
negatives the redistribution leaves the distribution unchanged.
The intervention is simultaneous across all three terms. It measures
their combined effect. The shuffled condition also introduces stochastic
target noise. Interpret it alongside the uniform condition.

## Colab

Use a GPU runtime with Sketchy extracted under `/content/sketchy/Sketchy`. Use a separate runtime if another experiment is still running.

```python
from pathlib import Path
import subprocess

repo = Path("/content/KD-SBIR")
branch = "experiment/kd-negative-controls"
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
OUTPUT = "/content/negative_controls"

!/content/sbir-sweep/bin/python -u -m src.negative_controls \
    --root "{ROOT}" --dataset {DATASET} --teacher dfn5b_h14 --backbone ViT-B/32 \
    --modes original uniform shuffled --shuffle_seed 42 \
    --teacher_pretrain_epochs 1 --teacher_pretrain_batch_size 64 \
    --teacher_n_ctx_visual 9 --teacher_prompt_depth 12 --teacher_prompt_std 0.02 \
    --teacher_prompt_lr 0.03 --teacher_prompt_seed 42 --teacher_prompt_gradient_checkpointing \
    --teacher_momentum 0.9 --teacher_weight_decay 0.001 \
    --lambda_teacher_retrieval 1.5 --teacher_triplet_margin 0.3 \
    --epochs 5 --batch_size 64 --n_ctx_visual 3 --prompt_depth 12 \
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
- `comparisons.csv` gives Original minus Uniform and Original minus Shuffled
  in percentage points. It appears when both runs of a pair have finished.
- `results.json` includes split counts, teacher scores where used, configuration,
  per-depth initialization hashes, all results and a completion flag.
- `comparison.png` plots selected and final student mAP after all requested runs.

For a partial rerun use `--modes shuffled`.
Teacher adaptation is replayed for KD. Preserve the earlier ZIP when combining
subsets and keep the same seed and settings.

Run offline tests with `python -m unittest discover -s tests -v`.
