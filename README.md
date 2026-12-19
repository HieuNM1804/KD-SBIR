# KD-SBIR training-set retrieval

Branch `experiment/teacher-seen-unseen` starts from `experiment/selectable-teacher`
at `bd6c988`. It evaluates **only seen classes**. Use the numbers to inspect fit
on the training set. Zero-shot generalization requires a separate experiment.

1. Select one teacher and one dataset split. Load the original pretrained
   weights and train the sketch and photo prompt banks for the requested number
   of epochs. The default is one epoch.
2. Encode every seen sketch and every seen photo once with the final teacher.
   Report teacher seen retrieval before distillation. Keep the image and text
   features in memory and release the teacher.
3. Distill into a fresh OpenAI ViT-B/32 student using the original symmetric
   KD losses. Re-encode the same complete seen split after each student epoch.
   The default is five student epochs. No unseen validation or best-epoch
   selection runs.

## Colab

Enable a GPU runtime. The dataset root must directly contain the `sketch`
and `photo` folders. With an existing checkout and extracted datasets, run

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/teacher-seen-unseen
!git pull --ff-only origin experiment/teacher-seen-unseen
!python -m venv --without-pip --system-site-packages /content/sbir-seen
!python -m pip --python /content/sbir-seen install -q -r requirements.txt
```

Choose one dataset and one teacher per invocation. Set `TEACHER_EPOCHS` to
any positive integer. The example runs two teacher epochs, evaluates the
teacher once at epoch 2 and uses those same features for student training.
Teacher SGD keeps the configured learning rate and momentum state across
epochs. `STUDENT_EPOCHS` controls student training independently.

```python
%cd /content/KD-SBIR
DATASET = "sketchy_2"
TEACHER = "dfn5b_h14"
TEACHER_EPOCHS = 2
STUDENT_EPOCHS = 5
ROOT = {
    "sketchy_1": "/content/sketchy/Sketchy",
    "sketchy_2": "/content/sketchy/Sketchy",
    "tuberlin": "/content/tuberlin",
    "quickdraw": "/content/quickdraw",
}[DATASET]

!/content/sbir-seen/bin/python -u -m src.train \
    --root {ROOT} --dataset {DATASET} --teacher {TEACHER} \
    --teacher_pretrain_epochs {TEACHER_EPOCHS} --teacher_pretrain_batch_size 64 \
    --teacher_n_ctx_visual 9 --teacher_prompt_depth 12 \
    --teacher_prompt_std 0.02 --teacher_prompt_seed 42 \
    --teacher_prompt_lr 0.03 --teacher_momentum 0.9 --teacher_weight_decay 0.001 \
    --teacher_prompt_gradient_checkpointing \
    --lambda_teacher_retrieval 1.5 --teacher_triplet_margin 0.3 \
    --backbone ViT-B/32 --epochs {STUDENT_EPOCHS} --batch_size 64 \
    --n_ctx_visual 3 --prompt_depth 12 \
    --lr 0.11 --momentum 0.95 --weight_decay 1e-4 \
    --lambda_domain 2 --lambda_modality 2 --kd_temperature 0.07 \
    --photo_text_kd_temperature 0.15 --sketch_text_kd_temperature 0.02 \
    --test_batch_size 128 --retrieval_chunk_size 64 --workers 4 \
    --seed 42 --output_dir /content/seen_metrics --progress
```

| Teacher | Backbone | Weight source |
| --- | --- | --- |
| `dfn5b_h14` | ViT-H/14 QuickGELU | DFN5B |
| `dfn2b_l14` | ViT-L/14 | DFN2B s39b |
| `laion_h14` | ViT-H/14 | LAION-2B s32b |
| `metaclip_l14` | ViT-L/14 | MetaCLIP fullcc |
| `openai_l14` | ViT-L/14 | OpenAI |
| `openai_b32` | ViT-B/32 | OpenAI |

## Measurement protocol

The seen class list excludes the selected split's held-out classes from
`src/data_config.py`. Both stages freeze the backbone and optimize only
their independent deep visual prompt banks. The teacher uses batch-hard
sketch-to-photo triplets with cosine distance. Each sampled sketch has a
random same-class photo. A batch without a negative is skipped and counted.
Training drops partial batches. For validation, all seen sketches query all
seen photos, including the final partial batch and unsampled photos. Each
file occurs once in its respective list. No seen/unseen gallery mixing occurs.

On the local Sketchy-Ext-2 copy the seen split contains 104 classes, 57,587
sketches and 72,945 photos. At batch 64 this gives 899 full training batches.
The 51 remaining sketches still participate in every retrieval evaluation.
The runtime reports counts from the actual dataset.

| Split | Average precision | Precision |
| --- | --- | --- |
| `sketchy_1` | mAP@all | P@100 |
| `sketchy_2` | mAP@200 | P@200 |
| `tuberlin` | mAP@all | P@100 |
| `quickdraw` | mAP@all | P@200 |

Cosine scores use normalized FP32 features. AP@200 follows the original
TorchMetrics convention of averaging precision over relevant hits inside
the first 200 ranks, with zero for no hits. Full AP ranks all photos.
The retrieval chunk size limits simultaneous queries, preserving the entire
gallery. Reduce it or the image encoding batch size if device memory is tight.

## Output

Each run creates a timestamped directory under `--output_dir`. Both
`metrics.csv` and `metrics.json` are updated after the teacher and after
every student epoch. Rows give the stage, epoch, dataset, teacher, student,
seen image counts, mAP, precision and their cutoffs. Scores are fractions
between 0 and 1. JSON also contains the selected settings, class names,
teacher training statistics and completion flag. The teacher row always
uses the final epoch number. `teacher_training.history` contains training
losses for each teacher epoch. Only the final teacher is evaluated for retrieval.

The runner creates no model checkpoints, TensorBoard logs or persistent
teacher feature files. A new run always repeats teacher prompt training.
Pretrained backbone downloads may be reused by OpenCLIP and CLIP.
Gradient checkpointing only recomputes activations in memory.

Run small offline tests with `python -m unittest discover -s tests -v`.
