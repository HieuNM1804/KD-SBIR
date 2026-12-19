# Sketchy-Ext-2 inference benchmark

Run [the Colab benchmark](BENCHMARK.md) on branch
`experiment/sketchy2-inference-benchmark`. One command measures CLIP-AT,
SeCo-SBIR, DFN5B ViT-H/14 and the two prompted KD-SBIR students on the same
device and photo gallery. A separate row measures SeCo with precomputed prompts.
The benchmark does not start training.

## Inherited KD-SBIR training notes from main

## One-way teacher triplet with symmetric student KD

Branch: `experiment/teacher-triplet-sketch-photo-symmetric-kd`, based directly on
`040515e0bba195f7301d1bc8552c33a3eb6cc495` (one-way teacher triplet).

Teacher pretraining keeps sketch anchors with batch-hard same-class positive
photos and different-class negative photos. Its triplet loss has no photo-anchor
term and no factor of one half.

Each student KD term (domain, photo-text, sketch-text) uses
`0.5 * (KL(teacher || student) + KL(student || teacher))`.
Both KL terms update only the student. Domain distributions remain sketch queries
over photo candidates; the reverse KL does not transpose the retrieval matrix.
The text losses retain main's symmetric formulation over class candidates.
Temperatures and outer objective weights remain unchanged:
`lambda_domain * domain + lambda_modality * (photo_text + sketch_text)`.

Teacher architecture, pretraining, cache metadata, and optimizer settings match
the base. Existing caches from `experiment/teacher-triplet-sketch-photo` (including
the forward-KL student branch) can be reused. Main's two-way teacher caches remain
incompatible because `teacher_triplet_direction` differs.

Run the focused CPU checks with:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

This branch keeps the DFN5B teacher visual-prompt pretraining pipeline from
`experiment/teacher-visual-prompt-tuning`. The teacher has separate photo and
sketch deep visual prompts, learns only from retrieval triplet loss, and is
validated on the unseen retrieval split after each pretraining epoch.

The student CLIP backbone is fully frozen. Its only trainable parameters are
independent photo and sketch deep visual prompts. The student text encoder has
no learnable prompt tokens and remains fully frozen. Image-text distillation
uses fixed CLIP features from these modality-specific templates:

- `a photo of a {class}.`
- `a sketch of a {class}.`

The student objectives are sketch-photo relational KD, photo-text KD, and
sketch-text KD. Setting an objective weight to zero disables that objective.

```bash
!python -m src.train \
    --root /kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy \
    --dataset sketchy_1 \
    --epochs 7 \
    --workers 8 \
    --batch_size 64 \
    --test_batch_size 1024 \
    --n_ctx_visual 3 \
    --prompt_depth 12 \
    --lambda_domain 1.0 \
    --lambda_modality 1.0 \
    --photo_text_kd_temperature 0.2 \
    --sketch_text_kd_temperature 0.02 \
    --lr 1e-3 \
    --momentum 0.94 \
    --weight_decay 1e-3 \
    --teacher_pretrain_epochs 4 \
    --teacher_pretrain_batch_size 64 \
    --teacher_n_ctx_visual 3 \
    --teacher_prompt_depth 12 \
    --teacher_prompt_std 0.02 \
    --teacher_prompt_lr 3e-5 \
    --teacher_prompt_seed 42 \
    --teacher_momentum 0.9 \
    --teacher_weight_decay 1e-3 \
    --lambda_teacher_retrieval 1.5 \
    --teacher_triplet_margin 0.2 \
    --seed 42 \
    --exp_name teacher_visual_student_visual_only \
    --progress
```

Teacher caches are named from the dataset and complete teacher configuration.
Changing only student prompts, losses, or optimizer settings reuses a compatible
teacher cache. Use `--rebuild_teacher_cache` only when intentionally replacing
that cache.

Teacher prompt pretraining keeps the epoch with the highest unseen P@K, restores
that prompt state, and materializes the distillation cache from it. Student
checkpoints are also ranked by unseen P@K instead of mAP. Ties keep the earlier
teacher epoch. Neither state cloning nor checkpoint serialization consumes RNG.
Because unseen labels determine both selections, this setting has test-set
model-selection leakage and is not a strict inductive ZS-SBIR protocol.
