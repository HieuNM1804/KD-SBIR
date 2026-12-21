# Inference on Sketchy-Ext-2

This branch adds a benchmark to KD-SBIR main at `741ea27`. It leaves the training
code and split definitions unchanged. All five methods and a separate cached
SeCo variant run in a single process on one host. Nothing is trained.

## Colab

For the default GPU run, extract Sketchy so that `/content/sketchy/Sketchy` contains
`sketch/` and `photo/`. Use a fresh checkout or the existing one.

```python
%cd /content
!test -d KD-SBIR/.git || git clone https://github.com/HieuNM1804/KD-SBIR.git
%cd /content/KD-SBIR
!git fetch origin
!git switch experiment/sketchy2-inference-benchmark
!git pull --ff-only origin experiment/sketchy2-inference-benchmark
!python -m venv --without-pip --system-site-packages /content/sbir-bench
!python -m pip --python /content/sbir-bench install -r requirements-benchmark.txt
```

These commands also work with a partially created environment after an
`ensurepip` failure. They skip pip bootstrapping and use
[Colab's pip to target the virtual environment](https://pip.pypa.io/en/stable/topics/python-option/).
The environment inherits Colab's PyTorch and Torchvision. Its Transformers
and Hugging Face Hub dependencies stay separate from the notebook kernel.

```python
%cd /content/KD-SBIR
!/content/sbir-bench/bin/python -u -m src.benchmark_sketchy2 \
    --root /content/sketchy/Sketchy \
    --models clipat seco dfn5b_h14 clip_b32 tinyclip_61m seco_cached \
    --devices cuda cpu --e2e-device cuda \
    --gpu-precision fp16 --cpu-precision fp16 --cpu-threads 8 \
    --warmup 30 --gpu-iterations 1000 --cpu-iterations 100 --e2e-iterations 1000 \
    --seed 42 \
    --gallery-batch-size 64 --workers 2 \
    --output-dir /content/sketchy2_benchmark
```

This is also the default configuration. Only `--root` is needed when the data
is in a different directory. The first run downloads three original backbones,
the TinyCLIP configuration and five pinned Python source files. Allow about
5 GB of disk space in addition to Sketchy and the environment. Downloads are
verified before use. The default cache is `/content/encoder_cost_models`.
Use `--models-root PATH` to reuse a cache and `--download-mode offline` to
require all requested files to be present and verified.

Use `--iterations 100` alone to reproduce the original 100 samples per stage.
Stage-specific counts override the shared count regardless of argument order.
For an initial check replace the sampling and device flags with
`--warmup 1 --iterations 2 --devices cuda`. This still
builds the entire photo gallery. To reduce memory use, decrease
`--gallery-batch-size` or use `--workers 0`. These only affect gallery creation.
For CPU-only testing use `--devices cpu --e2e-device cpu`. A missing CUDA device
causes an error when CUDA is requested. Precision never silently changes.
CPU FP16 can be slow, especially for the uncached SeCo text transformer.

## CPU E2E with a synthetic gallery

Run the installation cell above in a CPU runtime. The Sketchy root only
needs the `sketch/` hierarchy, including the 104 seen class names used by
SeCo. This configuration measures a **synthetic-gallery latency proxy**.
Use a separate table from the full real-gallery benchmark.

```python
%cd /content/KD-SBIR
!/content/sbir-bench/bin/python -u -m src.benchmark_sketchy2 \
    --root /content/sketchy/Sketchy \
    --models clipat seco_cached clip_b32 tinyclip_61m dfn5b_h14 \
    --devices cpu --e2e-device cpu --e2e-only --synthetic-gallery \
    --cpu-precision fp16 --cpu-threads 8 --warmup 30 --e2e-iterations 50 \
    --seed 42 --output-dir /content/cpu_synthetic
```

The 30 warm-up and 50 measured sketch files are real, distinct and shared
across methods. Each timed call opens and decodes the file, preprocesses
it, runs the actual sketch encoder and searches 12,552 resident FP32
vectors by cosine similarity with sorted top-200 scores and indices.
P95 is sensitive to outliers at 50 samples.

- `--synthetic-gallery` skips all gallery photo reads and encoding. A private
  seeded CPU generator samples independent standard Gaussian rows, followed
  by L2 normalization. The four 512-dimensional models see identical vectors.
  DFN5B uses 1,024 dimensions. Each bank's seed, shape and checksum appear in
  `summary.json`. Vector generation and model initialization are outside timing.
  The score distribution can affect top-K latency. The vector IDs have no
  photo labels, and no accuracy can be measured with this gallery.
- `--e2e-only` skips standalone encoder timings and FLOP profiling. Only the
  E2E device is loaded. Omitting both switches preserves the default protocol.
- The synthetic result directory starts with `synthetic_`. Both CSV files
  and the Markdown and JSON reports identify the synthetic protocol.

```python
from pathlib import Path
import json, shutil
from google.colab import files

run = max(Path("/content/cpu_synthetic").glob("synthetic_*"), key=lambda p: p.stat().st_mtime)
report = json.loads((run / "summary.json").read_text())
print("Complete", report["complete"])
files.download(shutil.make_archive("/content/cpu_synthetic_results", "zip", run))
```

## Default benchmark results

Each invocation writes a separate timestamped folder under the output path.

| File | Contents |
| --- | --- |
| `benchmark.csv` | Model, Params (M), GFLOPs, GPU ms, CPU ms, E2E P50, E2E P95 |
| `benchmark.md` | The table and the device information for reporting |
| `samples.csv` | Individual durations in ms, stage, device and E2E sketch path |
| `summary.json` | Full protocol, ordered photo paths, path fingerprint, queries, parameters, operation counts, source revisions, hardware, timing samples and completion state |

The GPU phase runs first by default. Each finished stage is written to disk.
Check `complete` in the JSON and the requested devices and methods before using
the table. Missing columns for an omitted device are blank. The report records
CPU name and threads, GPU name and VRAM, driver, CUDA, cuDNN, PyTorch, other
package versions and the Git commit. Use one run for all rows of the paper.
The path hash covers ordered relative names. It does not verify image bytes.

## What is timed

- **Encoder latency** is the median synchronized wall time for one sketch
  with a seeded 224 × 224 input tensor already on the device. It includes
  prompt operations, projection and feature normalization. This reproduces
  the scope of `experiment/prompted-encoder-cost` at `622dafc`.
- **E2E latency** is the wall time for one real sketch. It starts before
  opening the file and ends after sorted top-200 scores and gallery indices
  are available on the CPU. It includes image decoding, RGB conversion,
  resize and normalization, transfer, inference, cosine search, selection
  and result transfer. The filesystem is primed equally for all methods.
  Each call still reads and decodes the file. No preprocessed query tensor
  or sketch embedding is reused. There is no UI, network or thumbnail rendering.
- **Gallery** uses all photo files from the 21 unseen classes in
  `src/data_config.py`. The reference split has 12,694 sketches and 12,552
  photos. The same sorted paths are used throughout. Each architecture
  builds its own resident, L2-normalized FP32 gallery. Both SeCo rows reuse
  the same gallery when requested together. Model setup, the one-time
  embedding build and cache construction are outside the query timer.
  Gallery duration and shape are recorded separately.
- **Sampling** uses seed 42 and the same 30 distinct warm-up sketches and
  1,000 other distinct measured sketches for every model. The GPU encoder
  runs 1,000 timed calls and the CPU encoder runs 100, each after 30 warm-up
  calls on a resident tensor. Batch size is one.
  CUDA is synchronized before and after each timed call. P50 is the median
  and P95 uses linear interpolation between sorted samples. Encoder and
  E2E timings are independent measurements.
- **Parameters** count weights active for one sketch, frozen or learned.
  Photo-only parameters and training-only components are excluded. The JSON
  also gives parameter totals for the deployed retrieval modules. Cached SeCo
  prompt tensors are derived data and their element count is listed separately.
- **GFLOPs** use two FLOPs per MAC for patch convolution, attention products,
  linear layers and projection products on one query. SeCo additionally
  includes its text products, prompt projections, both adapters and logits.
  Search, bias, activation, normalization and softmax are excluded. An extra
  untimed PyTorch operation count checks the formula with attention unfused.
  A difference greater than 0.1% fails the run.

## Implementations

| Row | Inference path |
| --- | --- |
| CLIP-AT | [Sketch_LVM LN_prompt](https://github.com/aneeshan95/Sketch_LVM/blob/ca33be98cb9f986813f611c997ceaa474b0bc96e/src/model_LN_prompt.py), OpenAI B/32, three shallow prompts per modality |
| SeCo-SBIR | [ECCV extract_feature](https://github.com/iamclone-rs/ECCV/blob/c3ac5dfe6502ed0d6ef5e33ae7506697e804b180/src/model.py), separate OpenAI B/32 visual branches, two context tokens, 12 layers, 104 seen class names |
| Teacher ViT-H/14 | DFN5B, main's teacher controller, nine tokens per layer, depth 12 |
| KD-SBIR ViT-B/32 | Main's OpenAI visual forward, three tokens per layer, depth 12 |
| KD-SBIR TinyCLIP-61M | Prompted TinyCLIP-61M/32 vision tower and projection, three tokens per layer, depth 12 |
| SeCo-SBIR (cached prompts) | Same initialized model, both sets of text-guided visual inputs computed once and checked against the original path, image adapter retained |

The runner loads the pinned upstream backbone definitions and inference methods
after verifying their SHA-256 digests. It skips trainer imports, training losses
and the frozen training reference. CLIP-AT and SeCo follow the repositories'
ImageNet normalization. The other three use main's CLIP normalization.
All inputs use direct 224 × 224 resizing.

The original SeCo path tokenizes class names and runs the text encoder,
projections, adapters and class logits on every call to `extract_feature`.
The cached variant omits repeated text work and unused classification logits.
The runner checks both sketch and photo embeddings for agreement before timing.
Report this optimization separately from the original method.

The default uses pretrained backbones with initialized prompts and adapters.
These measurements describe inference cost. They do not establish the
retrieval accuracy of trained checkpoints. To supply existing KD-SBIR prompt
weights use `--teacher-prompts CACHE.pt`, `--clip-prompts STUDENT.ckpt` and
`--tiny-prompts TINY.ckpt`. They must match the prompt shapes above.

## Tests

```bash
python -m unittest discover -s tests -v
```

Set `SBIR_TEST_MODELS` to the populated model cache to include the optional
offline integration check for the pinned baseline sources, visual weights,
FLOPs and cached SeCo parity.
