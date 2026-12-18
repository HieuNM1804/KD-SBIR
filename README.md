# KD-SBIR with ground-truth supervision

`experiment/student-hard-label` starts from `main` at `741ea27`. Training uses
only the class of each sketch and its randomly sampled same-class photo.
No teacher weights, teacher feature cache, triplet loss or KL loss are used.
Both CLIP encoders stay frozen. Only the independent sketch and photo deep
visual prompts receive gradients.

## Loss

For each sketch, softmax runs over **every photo in the batch** using cosine
similarity divided by `--kd_temperature`. The positive mask is 1 for every
same-class photo. Average the negative log probabilities over those photos,
then average across sketches. For a cat sketch and `[cat A, cat B, dog]`, the
mask is `[1, 1, 0]` and the loss is `-(log p_A + log p_B) / 2`. The dog still
contributes to the denominator. There is no photo-to-sketch term.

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
!git switch experiment/student-hard-label
!git pull --ff-only origin experiment/student-hard-label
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
    --exp_name hard_label_sketchy_2 --progress
```

Validation runs on unseen classes each epoch. Find the best P@K checkpoint
and `last.ckpt` under `saved_models/hard_label_sketchy_2/`. The TensorBoard
logs are in `tb_logs/hard_label_sketchy_2/`.

## CPU tests

```bash
python -m unittest discover -s tests -v
```
