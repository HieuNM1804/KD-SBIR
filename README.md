# KD-SBIR with one selectable CLIP teacher

The `experiment/selectable-teacher` branch uses the distillation code from
`main` at `741ea27` and the local training defaults. Select a single teacher
for each run with `--teacher`. The student is controlled separately by
`--backbone` and defaults to OpenAI ViT-B/32.

| `--teacher` | Architecture | Pretrained weights | Embedding size |
| --- | --- | --- | --- |
| `dfn5b_h14` (default) | ViT-H/14 QuickGELU | DFN5B | 1024 |
| `dfn2b_l14` | ViT-L/14 | DFN2B S39B | 768 |
| `laion_h14` | ViT-H/14 | LAION-2B S32B B79K | 1024 |
| `metaclip_l14` | ViT-L/14 | MetaCLIP FullCC | 768 |
| `openai_l14` | ViT-L/14 | OpenAI | 768 |
| `openai_b32` | ViT-B/32 | OpenAI | 512 |

## Teacher weights

- `--teacher_pretrain_epochs 0` uses the selected checkpoint directly. Both
  encoders are frozen and no teacher prompts are added. This mode ignores any
  prompt cache file and creates the teacher features in memory for the run.
- `--teacher_pretrain_epochs 1` (default) trains independent sketch and photo
  visual prompts for one epoch with the teacher backbone frozen. Use any
  positive integer for more epochs. Training uses sketch-to-photo batch-hard
  triplets and restores the prompts with the best unseen P@K.
- The prompted mode reuses compatible features from `--teacher_cache_dir`.
  Its cache key includes the split, data paths, model, pretrained tag, output
  dimension and teacher settings. An incompatible explicit
  `--teacher_cache_path` raises an error. Use `--rebuild_teacher_cache` to
  train prompts again and replace the corresponding cache.

With `openai_b32`, the teacher and default student use the same verified
OpenAI checkpoint file. They are separate models with independent prompts.
The teacher is released before student optimization begins.

## Colab with an existing checkout

Enable a GPU runtime and run this cell.

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/selectable-teacher
!git pull --ff-only origin experiment/selectable-teacher
%pip install -q -r requirements.txt
```

Set `TEACHER` and `PRETRAIN_EPOCHS` in the next cell. The example uses the
original OpenAI ViT-B/32 as the teacher. Changing the epoch count to 1 enables
teacher prompt training. The experiment name separates the resulting checkpoints.

```python
TEACHER = "openai_b32"
PRETRAIN_EPOCHS = 0
DATASET = "sketchy_2"
ROOT = "/content/sketchy/Sketchy"
EXP_NAME = f"kd_{DATASET}_{TEACHER}_pre{PRETRAIN_EPOCHS}"

!python -m src.train \
    --root {ROOT} --dataset {DATASET} \
    --teacher {TEACHER} --teacher_pretrain_epochs {PRETRAIN_EPOCHS} \
    --teacher_cache_dir /content/teacher_cache \
    --exp_name {EXP_NAME} --progress
```

The root must contain `sketch/` and `photo/`. The available splits are
`sketchy_1` (CLI default), `sketchy_2`, `tuberlin` and `quickdraw`. Change
the root when switching datasets. Use `--epochs` for the student epoch count.
The two epoch counts are independent.

## Distillation and defaults

The frozen student encoders use separate deep visual prompts for photos and
sketches. Text features use `a photo of a {class}.` and `a sketch of a {class}.`
over all seen classes. Each KD term averages both directions of KL divergence.
Both directions compare the same candidate set. The domain term always uses
sketch queries and photo candidates.

```text
loss = lambda_domain * KD(sketch -> photo)
     + lambda_modality * (KD(photo -> text) + KD(sketch -> text))
```

| Setting | Local default |
| --- | --- |
| Student epochs, batch size, workers, seed | 1, 64, 8, 42 |
| Student tokens per layer, depth | 3, 12 |
| Student SGD learning rate, momentum, weight decay | 0.11, 0.95, 0.0001 |
| Teacher epochs, batch size, tokens per layer, depth | 1, 64, 9, 12 |
| Teacher SGD learning rate, momentum, weight decay | 0.03, 0.9, 0.001 |
| Teacher retrieval weight, triplet margin | 1.5, 0.3 |
| Domain weight, modality weight | 2, 2 |
| Sketch-photo, photo-text, sketch-text temperatures | 0.07, 0.15, 0.02 |

The teacher uses `--teacher_pretrain_batch_size` for feature extraction in
both modes. The validation batch size is `--test_batch_size` (default 1024).
Reduce the corresponding batch size if a large teacher exceeds GPU memory.

Student checkpoints are saved in `saved_models/<exp_name>/` as the best
unseen P@K checkpoint and `last.ckpt`. As in `main`, selecting checkpoints
by unseen P@K uses test labels for model selection.

Run the offline tests with `python -m unittest discover -s tests -v`.
