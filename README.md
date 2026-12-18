# KD-SBIR with one-hot sketch-to-photo targets

`experiment/student-onehot` branches from `experiment/student-hard-label`
at `e85371c`. Each sketch keeps its randomly sampled same-class photo.
No teacher weights, teacher feature cache, triplet loss or KL loss are used.
Both CLIP encoders stay frozen. Only the independent sketch and photo deep
visual prompts receive gradients.

## Loss

For each sketch, softmax runs over **every photo in the batch** using cosine
similarity divided by `--kd_temperature`. Only the paired photo in the same
batch position is positive. All other positions are negatives, including
other photos of the same class. Given `[cat A, cat B, dog]`, the first cat
sketch targets `[1, 0, 0]` and the second targets `[0, 1, 0]`. For a batch of
64 pairs the target indices are `0..63`. The loss is the mean of `-log p(i|i)`
across sketch rows. There is no photo-to-sketch term. The sampler and
class-based retrieval evaluation are unchanged.

Both image-text terms use cross-entropy over all seen classes with separate
frozen text templates `a photo of a {class}.` and `a sketch of a {class}.`.
Each uses its own temperature. Both fall back to `--image_text_kd_temperature`
(0.1). The `kd` options retain the names used by `main`.

```text
loss = lambda_domain * sketch_to_photo
     + lambda_modality * (photo_to_text + sketch_to_text)
```

The defaults from `main` include `--lambda_domain 3 --lambda_modality 0`.
The following Colab example explicitly enables both losses and selects a
separate experiment name to keep checkpoints distinct from other branches.

## Colab with a GPU

For an existing checkout, run the first cell from your notebook.

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/student-onehot
!git pull --ff-only origin experiment/student-onehot
%pip install -q -r requirements.txt
```

Use a root with `sketch/` and `photo/` subdirectories. Choose the corresponding
root for `sketchy_1`, `sketchy_2`, `tuberlin` or `quickdraw`.

```python
!python -m src.train \
    --root /content/sketchy/Sketchy --dataset sketchy_2 \
    --backbone ViT-B/32 --epochs 5 --workers 4 \
    --batch_size 64 --test_batch_size 1024 \
    --n_ctx_visual 3 --prompt_depth 12 \
    --lambda_domain 2 --lambda_modality 2 \
    --kd_temperature 0.07 --photo_text_kd_temperature 0.15 \
    --sketch_text_kd_temperature 0.02 \
    --lr 0.11 --momentum 0.95 --weight_decay 1e-4 --seed 42 \
    --exp_name onehot_sketchy_2 --progress
```

Validation runs on unseen classes each epoch. Find the best P@K checkpoint
and `last.ckpt` under `saved_models/onehot_sketchy_2/`. The TensorBoard
logs are in `tb_logs/onehot_sketchy_2/`.

## CPU tests

```bash
python -m unittest discover -s tests -v
```
