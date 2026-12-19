# Across-dataset SBIR with one-hot supervision

`experiment/across-dataset-onehot` starts from `experiment/across-dataset-sbir`
at `4bd1ad8`. The default mode is `onehot`. It uses the same loss as
`experiment/student-onehot` at `5d5fbe4`. Use `--mode kd` to run the
DFN5B distillation pipeline on the same source and target splits.

## Colab with an existing checkout

Enable a GPU and install dependencies from this branch.

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/across-dataset-onehot
!git pull --ff-only origin experiment/across-dataset-onehot
%pip install -q -r requirements.txt
```

Each dataset root must directly contain `sketch/` and `photo/`.
Choose `tuberlin` or `quickdraw`. The example uses the across branch's
default of one student epoch. Set `EPOCHS` to match your comparison run.

```python
TARGET = "tuberlin"
MODE = "onehot"
EPOCHS = 1
ROOT = "/content/sketchy/Sketchy"
TARGET_ROOT = f"/content/{TARGET}"

!python -m src.train \
    --mode {MODE} --backbone ViT-B/32 \
    --root {ROOT} --dataset sketchy_1 \
    --target_root {TARGET_ROOT} --target_dataset {TARGET} \
    --epochs {EPOCHS} --batch_size 64 --test_batch_size 1024 --workers 8 \
    --n_ctx_visual 3 --prompt_depth 12 \
    --lambda_domain 2 --lambda_modality 2 \
    --kd_temperature 0.07 --photo_text_kd_temperature 0.15 \
    --sketch_text_kd_temperature 0.02 \
    --lr 0.11 --momentum 0.95 --weight_decay 1e-4 --seed 42 --progress
```

## Training modes

- **One-hot supervision** loads only OpenAI CLIP ViT-B/32. Each sketch
  is paired with a randomly sampled same-class photo. The only positive
  is the photo in the same batch position. Other rows remain negatives
  even if their labels match. Image-text classification uses the true
  class among all seen source classes. Teacher and teacher-cache options
  are ignored, including existing cache paths.
- **KD** loads DFN5B or reuses a compatible source cache. The default
  trains teacher prompts for one epoch using sketch-to-photo batch-hard
  triplets. In this mode, `--teacher_pretrain_epochs 0` uses the original
  frozen teacher when no cache path is given. Student distillation averages
  both KL directions for each of the three distributions, as on the original
  across branch.

Only the student's independent sketch and photo visual prompts are optimized
in the student stage. Both CLIP encoders are frozen. The text templates are
`a photo of a {class}.` and `a sketch of a {class}.`. Temperature flags keep
their original names in both modes. The default one-hot loss is

```text
2 * CE(sketch_to_photo / 0.07, paired_row)
+ 2 * (CE(photo_to_text / 0.15, class) + CE(sketch_to_text / 0.02, class))
```

## Evaluation

Both built-in directions train on the same Sketchy-1 seen classes. Each epoch
is evaluated on the source unseen split. The best source P@100 checkpoint is
restored before target evaluation. This uses source unseen labels for model
selection. No target image or score participates in training or selection.

| Source | Target | Target classes | Target metrics |
| --- | --- | ---: | --- |
| `sketchy_1` | `tuberlin` | 21 | mAP@all, P@100 |
| `sketchy_1` | `quickdraw` | 11 | mAP@all, P@100 |

The exact lists are in `src/data_config.py`. For custom directions,
`--target_classes_file` accepts one target directory name per line.

Checkpoints go into `saved_models/across_<mode>_<source>_to_<target>/` by
default. Use `--exp_name` to choose a different name. The directory contains
the best source checkpoint, the last source checkpoint and a `*.target.json`
report alongside the best checkpoint. Read `target_mAP@all` and
`target_P@100` for the comparison. JSON stores fractions, and the final
console line for the target prints percentages. The target is evaluated
once, even when the best and last source epochs differ.

## Kaggle

Use the scripts from this branch. The online and offline cells pin the
training source to `ebed4f892a15a137a3d5de8b7de35152b50e0d99`.

1. Run `test/kaggle_across_online.py` with Internet enabled. Save the output.
   The default bundle downloads only the student. For teacher distillation,
   set `ACROSS_MODE = "kd"` before running both setup cells.
2. Attach the bundle, Sketchy and the target dataset to an offline GPU
   notebook. Set `ACROSS_TARGET_DATASET = "tuberlin"` or `"quickdraw"`.
   Use `ACROSS_TARGET_ROOT` to override automatic discovery. Run
   `test/kaggle_across_offline.py`.
3. Run `test/kaggle_train.ipy` in the same session. It uses the restored
   mode and paths.

Run offline tests with `python -m unittest discover -s tests -v`.
