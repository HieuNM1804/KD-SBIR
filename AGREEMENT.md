# Pairwise teacher agreement on seen KD batches

Run `python -m src.teacher_agreement` on branch `experiment/teacher-agreement`.
It compares the distributions used for knowledge distillation. The default
run uses the five Table 7 teachers, one Sketchy-Ext-2 sampler epoch, and
no student or unseen validation.

## Colab

Start with the existing repository and an extracted dataset. The root
contains `sketch/` and `photo/`. Enable a GPU if any cache is missing.

```python
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/teacher-agreement
!git pull --ff-only origin experiment/teacher-agreement
!python -m venv --without-pip --system-site-packages /content/sbir-agreement
!python -m pip --python /content/sbir-agreement install -q -r requirements.txt
```

```python
%cd /content/KD-SBIR
DATASET = "sketchy_2"
ROOT = {"sketchy_1": "/content/sketchy/Sketchy",
        "sketchy_2": "/content/sketchy/Sketchy",
        "tuberlin": "/content/tuberlin",
        "quickdraw": "/content/quickdraw"}[DATASET]
CACHE = "/content/teacher_cache"
TEACHERS = "openai_l14 metaclip_l14 dfn2b_l14 laion_h14 dfn5b_h14"

!/content/sbir-agreement/bin/python -u -m src.teacher_agreement \
    --root "{ROOT}" --dataset {DATASET} --teachers {TEACHERS} \
    --teacher_cache_dir "{CACHE}" --output_dir /content/teacher_agreement \
    --batch_size 64 --seed 42 --top_k 1 5 10 \
    --kd_temperature 0.07 --photo_text_kd_temperature 0.15 --sketch_text_kd_temperature 0.02 \
    --teacher_pretrain_batch_size 64 --teacher_n_ctx_visual 9 --teacher_prompt_depth 12 \
    --teacher_prompt_lr 0.03 --teacher_momentum 0.9 --teacher_weight_decay 0.001 \
    --teacher_triplet_margin 0.3 --lambda_teacher_retrieval 1.5 \
    --test_batch_size 128 --workers 4
```

Select any two or more distinct keys. The sixth available key is `openai_b32`.
For example, `TEACHERS = "openai_l14 dfn5b_h14"` compares a single pair.
To require existing caches and prevent any teacher training, append
`--cache_only`. A complete set of caches works on CPU as well.

## Exact shuffled JSD baseline

Add `--shuffled_jsd` to the command above to measure original and shuffled JSD
in one pass. For the five Table 7 teachers and the default training settings,
run the following after the installation cell.

```python
%cd /content/KD-SBIR
!/content/sbir-agreement/bin/python -u -m src.teacher_agreement \
    --root /content/sketchy/Sketchy --dataset sketchy_2 \
    --teachers openai_l14 metaclip_l14 dfn2b_l14 laion_h14 dfn5b_h14 \
    --teacher_cache_dir /content/teacher_cache --output_dir /content/jsd_control \
    --batch_size 64 --seed 42 --test_batch_size 256 --workers 8 \
    --kd_temperature 0.07 --photo_text_kd_temperature 0.15 --sketch_text_kd_temperature 0.02 \
    --shuffled_jsd
```

For each row and teacher pair, leave one teacher fixed. Permute the other
teacher's negative probabilities uniformly over the negative slots of that
row. This preserves entropy and every positive probability. Sketch-to-photo
fixes every photo from the query class, including repeated slots. Both text
branches fix the ground-truth class. Both measurements use the same teacher
features and batch plan. A previous ZIP of summary statistics lacks the
per-query probabilities, so rerun with the flag using caches if available.

The calculation integrates over all permutations exactly. In the identity
`JSD(p,q) = H((p+q)/2) - (H(p)+H(q))/2`, only the mixture entropy changes.
For `m` negatives, every negative pair `(p_i, q_j)` is matched with probability
`1/m`. Sum the entropy contributions for those `m²` pairings and divide by
`m` to obtain the expected negative part of the mixture entropy. With zero
or one negative, shuffling leaves the row unchanged. No Monte Carlo draws
are required. The training and batch sampler seed still applies.

The terminal and `jsd_summary.csv` show one row per branch averaged over all
teacher pairs. The same values appear under `jsd_summary` in `summary.json`.
The per-pair values are in `pairs.csv`. All three columns are in bits.

| Column | Meaning |
| --- | --- |
| `jsd_bits` | Original JSD |
| `jsd_shuffled_bits` | Expected JSD under uniform negative shuffling |
| `jsd_delta_bits` | Expected shuffled JSD minus original JSD |

A positive delta indicates closer alignment of the actual negative assignments
than expected under this permutation. It does not measure the benefit of KD
for student retrieval. Report each branch separately.

## Data and weights

- The directory should contain trusted `.pt` files from
  `experiment/selectable-teacher` at `bd6c988`. The scan checks the top
  level, including renamed files. It matches version 6, teacher model and
  pretraining tag, all training settings, ordered class names, counts and
  fingerprints of relative sketch and photo paths. The fingerprints cover
  file names and order, not pixel contents. Changing the mount point is fine.
- Only caches with a single epoch of prompt training and the requested
  configuration are eligible. Multiple matches for one key require a directory
  with one match per key. A matching file with malformed feature tensors is
  rejected. Incompatible metadata is skipped, with a reason in the log.
- A missing teacher is adapted once from its original checkpoint using the
  same code as the seen training branch. Defaults include two prompt banks,
  9 tokens per layer at depth 12, initialization std 0.02 and prompt seed 42.
  Training uses SGD, gradient checkpointing and sketch-to-photo batch-hard
  triplets. Teacher models are released sequentially. Only logits are retained
  in RAM for comparison. No checkpoint or feature cache is written. Backbone
  libraries may download their pretrained weights. Repeating the command will
  train missing teachers again.
- The query plan uses the actual student sampler at epoch zero, including
  independent same-class photo draws, their multiplicity and `drop_last=True`.
  It is constructed once and reused for all teachers. For the local Sketchy-2
  copy, 57,587 seen sketches yield 899 batches of 64 and 57,536 aligned rows.
  The remaining 51 sketches fall outside the complete KD batches.
  The run records the number of distinct sampled photos and the plan hash.

## Measurements

| Branch | Rows | Ordered candidates | Temperature |
| --- | --- | --- | ---: |
| Sketch → photo | Sampled sketches | 64 photo positions in the corresponding batch | 0.07 |
| Photo → text | Sampled photo occurrences | All seen photo text prompts | 0.15 |
| Sketch → text | Sampled sketches | All seen sketch text prompts | 0.02 |

For Sketchy-2, each text distribution has 104 candidates, one per seen class.
Templates are `a photo of a {class}.` and `a sketch of a {class}.`, with
underscores replaced by spaces. Each teacher uses its own text and image
embedding space. Cosine logits use FP32 after the same image feature storage
conversion as the original KD pipeline. The comparison operates on aligned
candidate scores, allowing teacher embedding dimensions to differ.

For each unordered teacher pair and branch, compute each metric per row,
then take the arithmetic mean across rows.

- **JSD in bits** uses the base-2 Jensen–Shannon divergence between softmax
  distributions, without a square root. Zero means equal distributions.
  The upper bound is one. The computation uses double-precision log probabilities.
- **Spearman ρ** is Pearson correlation of average ranks. Ranking logits preserves
  the mathematical softmax ordering and avoids underflow ties. A flat row in
  either teacher makes correlation undefined. These rows are counted separately
  and excluded from the Spearman mean. If no rows remain, the value is null.
- **Top-K agreement** is the size of the intersection divided by K, for
  K = 1, 5 and 10. Sketch-to-photo uses positions, including repeated photos.
  Text uses class indices. Ties prefer the earlier candidate position.

## Files and interpretation

A fresh timestamped output folder receives `pairs.csv` and `summary.json`
after each additional teacher. Five teachers yield ten unordered pairs and
30 rows. The five default PNGs show the three branches side by side for each
metric. `--shuffled_jsd` adds `heatmap_jsd_shuffled_bits.png`. The diagonal
is omitted. The JSON includes the source of each
teacher, settings, batch fingerprint, training statistics for fresh teachers
and a completion flag. Use a completed run for the report.

High agreement describes similarity in the supervision available to the
student. It cannot isolate the benefit of KD over a matched supervised baseline.
A low JSD can also result from diffuse distributions, so inspect the rank
and Top-K results alongside JSD.

Run offline checks with `python -m unittest discover -s tests -v`.
