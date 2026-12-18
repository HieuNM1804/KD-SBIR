# Supervised ViT-B/32 visual prompts without distillation

Use `python -m src.train_student`. This entry point loads only the original OpenAI ViT-B/32. Image and text weights, projections, layer norms and logit scale remain frozen. The independent sketch and photo visual prompt banks have 55,296 trainable parameters at default settings. The inherited `src.train` command remains the original KD experiment.

## Training

- Each sketch receives one random same-class photo from the seen training split. This pairing uses main's deterministic sampler keyed by seed, epoch and sketch index.
- For each sketch, draw one photo uniformly from batch rows with a different class. No mining by similarity. Skip the whole batch if there is no valid negative, including the classification and optimizer steps. Report skipped batches per epoch.
- Triplet loss averages `max(0, 0.3 + d(sketch, positive) - d(sketch, negative))` for cosine distance `d = 1 - cosine`.
- Each seen category gets a fixed text prototype per modality using `a sketch of a {class}.` and `a photo of a {class}.`. Replace underscores with spaces. Apply cross-entropy against ground-truth labels to the cosine logits multiplied by the frozen `exp(logit_scale)`.
- Default objective is `2 * triplet + 2 * (sketch_ce + photo_ce)`. Only visual prompts receive gradients. No teacher, KD targets or feature caches are loaded.
- SGD for 5 epochs with batch size 64, LR 0.11, momentum 0.95, weight decay 0.0001 and StepLR every 5 epochs with factor 0.1, as in main. Use 3 visual prompts for each of 12 layers and seed 42.

## Run one split

Use Python 3.12 or 3.13 with matching torch and torchvision. Install `pip install torchmetrics ftfy regex numpy pillow tqdm`. Each root has `sketch/<class>` and `photo/<class>`. Select a single split from `sketchy_1`, `sketchy_2` (default), `tuberlin`, `quickdraw`. Both Sketchy splits share a root.

```bash
python -m src.train_student --dataset sketchy_2 --root /data/Sketchy \
  --epochs 5 --batch_size 64 --test_batch_size 128 --workers 4 \
  --n_ctx_visual 3 --prompt_depth 12 --lr 0.11 --momentum 0.95 \
  --weight_decay 1e-4 --margin 0.3 --lambda_domain 2 --lambda_modality 2 --seed 42
```

Pass `--weights /path/to/ViT-B-32.pt` for offline use. Otherwise the original CLIP loader downloads the weights. In both cases the SHA-256 must match OpenAI's checkpoint.

## Kaggle

1. Paste `test/kaggle_online.py` into an online notebook and save its output as a version. It packages source, wheels and only ViT-B/32.
2. Attach the output and the desired dataset to an offline GPU notebook and paste `test/kaggle_offline.py` into a cell.
3. Run `test/kaggle_run.ipy` in a new cell. Edit DATASET to switch splits. Override ROOT when the dataset mount differs from the defaults. Every run starts from the frozen OpenAI weights.

## Evaluation and checkpoints

Evaluate unseen sketch-to-photo retrieval once per epoch with the same resize, normalization, cosine ranking and torchmetrics cutoffs as main. Sketchy-1 and TU-Berlin use mAP@all and P@100. Sketchy-2 uses mAP@200 and P@200. QuickDraw uses mAP@all and P@200.

Each run creates a timestamped directory under `student_results/<dataset>`. It contains `metrics.json` with training statistics, retrieval metrics as fractions, best and last rows, and two checkpoints. `best.ckpt` uses highest unseen P@K, retaining the earlier epoch for ties. This uses test labels for selection. Report it separately from the fixed final epoch in `last.ckpt`.

Checkpoints contain prompt weights, original backbone SHA-256, classes, training arguments, metrics and optimizer/scheduler states. To restore a prompted student for inference, supply the same original weights and use the saved prompt settings.

```python
import torch
from src.student import PromptStudent, load_backbone

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state = torch.load("best.ckpt", map_location="cpu", weights_only=True)
cfg = state["config"]
model = PromptStudent(load_backbone(None, device), state["classes"],
                      cfg["n_ctx_visual"], cfg["prompt_depth"], cfg["seed"]).to(device)
model.prompts.load_state_dict(state["prompts"])
model.eval()
```

Run `python -m unittest discover -s tests -v` for local network-free tests.
