# OpenAI ViT-B/32 self-distillation

This branch trains a one-hot teacher and a fresh student with the same OpenAI
ViT-B/32 checkpoint and training settings. Only the independent sketch and
photo visual prompts are trainable (3 tokens per layer, depth 12). The image
and text encoders stay frozen. Both stages start with identical random prompts
and the same batch order. Each stage starts a fresh SGD optimizer and StepLR
(step 5, gamma 0.1). The default schedule is five epochs **per stage**.

## Colab

With a GPU runtime, an existing checkout and a dataset root containing
`sketch/` and `photo/`, run these cells.

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/self-kd-onehot-b32
!git pull --ff-only origin experiment/self-kd-onehot-b32
%pip install -q -r requirements.txt
```

```python
!python -u -m src.train \
    --root /content/sketchy/Sketchy --dataset sketchy_2 \
    --epochs 5 --batch_size 64 --test_batch_size 128 --workers 4 \
    --n_ctx_visual 3 --prompt_depth 12 \
    --lr 0.1 --momentum 0.9 --weight_decay 1e-4 --seed 42 \
    --lambda_domain 2 --lambda_modality 2 --kd_temperature 0.07 \
    --photo_text_kd_temperature 0.15 --sketch_text_kd_temperature 0.02 \
    --retrieval_chunk_size 64 --output_dir /content/self_kd_results --progress
```

## Training and selection

1. Each seen sketch draws a random same-class photo. Teacher CD uses
   sketch-to-photo cross-entropy over the batch with only the paired position
   as the target. Other same-class slots are negatives. Teacher CM adds
   photo-to-text and sketch-to-text cross-entropies over all seen classes.
2. The highest **unseen P@K** selects the teacher, with the earliest epoch
   winning a tie. This uses unseen labels for model selection. Disclose that
   choice when reporting the experiment. The selected epoch's complete
   seen image features are kept in memory.
3. The student starts from the original pretrained backbone and new prompts.
   For each batch the teacher features are gathered by sketch and sampled
   photo indices. The student matches the teacher's distributions by averaging
   KL in both directions, separately for sketch-to-photo, photo-to-text and
   sketch-to-text. Frozen text features are identical across stages.
   Only the sampler uses class labels during student training.

Both stages use `2 × CD + 2 × (photo-text + sketch-text)` by default. Each
training epoch drops the incomplete batch. After each epoch the code evaluates
every sketch against every photo within each split separately, including
training images skipped by the sampler. All metrics use query means.

| Dataset | mAP | Precision |
| --- | --- | --- |
| sketchy_2 | @200 | @200 |
| sketchy_1, tuberlin | @all | @100 |
| quickdraw | @all | @200 |

## Outputs

Each run writes `metrics.csv` and `metrics.json` to a timestamped directory.
There is one row per stage, epoch and split (20 rows by default). Scores are
fractions. JSON includes the configuration, classes, best unseen epochs for
each model and a completion flag. Student best is informational. The final
epoch remains available in both files. No checkpoints or teacher feature
caches are written. OpenAI weights are downloaded on first use.

```python
from pathlib import Path
import pandas as pd

run = max(Path("/content/self_kd_results").glob("*/metrics.csv"), key=lambda p: p.stat().st_mtime)
display(pd.read_csv(run).pivot(index=["stage", "epoch"], columns="split", values=["mAP", "precision"]))
```

Run the offline tests with `python -m unittest discover -s tests -v`.
