# Direct supervision for CLIP and TinyCLIP

Branch `experiment/direct-supervised-students` starts from
`experiment/student-onehot` at `5d5fbe4`. One training run selects one
student. It trains independent sketch and photo visual prompts using paired
photos and seen-class labels. The image encoder, text encoder and projections
stay frozen. Training requires no teacher or distillation cache.

## Colab

Enable a GPU. For an existing checkout, run this cell.

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/direct-supervised-students
!git pull --ff-only origin experiment/direct-supervised-students
%pip install -q -r requirements.txt
```

Change `STUDENT` for each experiment. The first run downloads only the chosen
student. The dataset root must contain `sketch/` and `photo/`.

```python
STUDENT = "tinyclip61m"
DATASET = "sketchy_2"
ROOT = "/content/sketchy/Sketchy"

!python -m src.train \
    --student {STUDENT} --dataset {DATASET} --root {ROOT} \
    --epochs 5 --batch_size 64 --test_batch_size 128 --workers 4 \
    --n_ctx_visual 3 --prompt_depth 12 \
    --lr 0.11 --momentum 0.95 --weight_decay 1e-4 --seed 42 \
    --lambda_domain 2 --lambda_modality 2 \
    --kd_temperature 0.07 --photo_text_kd_temperature 0.15 \
    --sketch_text_kd_temperature 0.02 --progress
```

These are the defaults for Sketchy-2. The equivalent short command is
`python -m src.train --student tinyclip61m --root /content/sketchy/Sketchy`.

| Student | `--student` | Visual width | Trainable prompt parameters |
| --- | --- | ---: | ---: |
| OpenAI CLIP ViT-B/32 | `openai_b32` (default) | 768 | 55,296 |
| TinyCLIP ViT-61M/32 Text-29M | `tinyclip61m` | 640 | 46,080 |
| TinyCLIP ViT-45M/32 Text-18M | `tinyclip45m` | 549 | 39,528 |
| TinyCLIP ViT-40M/32 Text-19M | `tinyclip40m` | 512 | 36,864 |
| TinyCLIP ViT-22M/32 Text-10M | `tinyclip22m` | 370 | 26,640 |

The short keys `61m`, `45m`, `40m` and `22m` also work. The previous
`--backbone ViT-B/32` spelling remains valid.

## Loss and sampling

The loss is identical to the one-hot branch. For sketch row i, the only
positive is photo i. The loader samples that photo from the same seen class.
All other photo rows participate as negatives, even when their class matches.
The softmax uses cosine similarity over the entire batch of photos.

The two image-text terms classify each image against all seen classes with
the matching tokenizer and frozen student text tower. Each modality uses its
own template, `a sketch of a {class}.` or `a photo of a {class}.`.

```text
loss = 2 * CE(sketch_to_photo / 0.07, paired_row)
     + 2 * (CE(photo_to_text / 0.15, class) + CE(sketch_to_text / 0.02, class))
```

The inherited temperature flags retain their `kd` names for command
compatibility. The training sampler uses seed, epoch and sketch index to pick
a photo. Incomplete final training batches are dropped.

## Results

Validation uses unseen classes each epoch. Use the same metric and checkpoint
selection rule across all columns of a comparison.

| Split | Average precision | Precision |
| --- | --- | --- |
| `sketchy_1` | mAP@all | P@100 |
| `sketchy_2` | mAP@200 | P@200 |
| `tuberlin` | mAP@all | P@100 |
| `quickdraw` | mAP@all | P@200 |

By default the run writes to `saved_models/direct_<student>_<dataset>/`.
Use `--exp_name` to choose another directory name. The final lines print
the actual paths for the best P@K checkpoint, the last checkpoint and the
JSON report. The report contains `config`, `history`, `best` and `last`.
Scores are fractions in JSON and percentages in the final log.
The best epoch uses unseen P@K and retains the earlier epoch on ties, so it
uses unseen labels for selection. The last epoch is reported separately.

## Checkpoints and tests

By default the TinyCLIP loader verifies the original LAION-400M weights and
stores them under `~/.cache/kd_sbir/<student>/`. OpenAI CLIP uses
`~/.cache/clip/`. To run offline, provide `--weights` with the original
OpenAI or auto-pruned 22M/45M `.pt` file, or a 40M/61M directory containing
`config.json`, `tokenizer.json` and `model.safetensors`. The pinned
revisions and SHA-256 values are in `src/students.py`.
The 22M and 45M models use the previously vendored TinyCLIP implementation
under `src/tinyclip_vendor/` with its upstream license.

Use `--ckpt_path` to initialize from a matching training checkpoint. The
optimizer and epoch counter start fresh. For independent comparisons, omit
that option so each run starts from its original backbone.

Run `python -m unittest discover -s tests -v` for offline CPU checks.
