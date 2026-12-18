# Raw teacher retrieval on four unseen splits

Run `python -m src.infer_teachers` for all 20 combinations. This entry point loads one original pretrained visual tower at a time, freezes it in eval mode and encodes sketches and photos with identical weights under PyTorch inference mode. There is no prompt, text encoding, training, student or distillation step. The inherited `src.train` command is the original KD experiment and is outside this workflow.

| Teacher key | OpenCLIP model | Pretraining |
|---|---|---|
| dfn5b_h14 | ViT-H-14-quickgelu | dfn5b |
| dfn2b_l14 | ViT-L-14 | dfn2b_s39b |
| laion_h14 | ViT-H-14 | laion2b_s32b_b79k |
| metaclip_l14 | ViT-L-14 | metaclip_fullcc |
| openai_l14 | ViT-L-14 | openai |

Use Python 3.12 or 3.13 with matching torch and torchvision. Install `pip install open-clip-torch==3.2.0 torchmetrics "huggingface-hub<1" safetensors tqdm`. Without `--models-dir`, the program downloads pinned revisions from Hugging Face. With it, each file must be under `<models-dir>/<teacher key>/<filename>` as specified in `src/weights.py`. Both paths verify SHA-256. CUDA uses OpenCLIP FP16, CPU uses FP32.

```bash
python -m src.infer_teachers \
  --sketchy_1-root /data/Sketchy --sketchy_2-root /data/Sketchy \
  --tuberlin-root /data/tuberlin --quickdraw-root /data/quickdraw \
  --output-dir teacher_results --batch-size 32 --workers 4
```

To run a subset, append e.g. `--teachers dfn5b_h14 openai_l14 --datasets sketchy_2`. Each dataset root contains `sketch/<class>` and `photo/<class>`. All configured unseen class directories must contain images. Reduce batch size or workers to fit available memory.

## Evaluation

Use main's RGB resize to 224×224, CLIP normalization, unseen class lists, cosine similarity and torchmetrics calculations. Only unseen sketches query unseen photos. For each query the relevance label is category equality.

| Split | Unseen classes | mAP | Precision |
|---|---:|---|---|
| sketchy_1 | 25 | all | 100 |
| sketchy_2 | 21 | 200 | 200 |
| tuberlin | 30 | all | 100 |
| quickdraw | 30 | all | 200 |

Each completed combination updates `results.csv` and `results.json` in a new timestamped directory. The files contain fractions in [0, 1], cutoffs, sample counts, checkpoint SHA-256 and input root. The console shows percentages.

## Kaggle

1. Paste `test/kaggle_online.py` into an internet-enabled notebook. Save its outputs as a version. It packages the source, wheels and all five checkpoints.
2. Attach that output and the three datasets to the offline GPU notebook. Paste `test/kaggle_offline.py` into one cell.
3. Run `test/kaggle_run.ipy` in the next cell. The default roots are in `src/retrieval.py`. Override them if your mounts differ. Save the output directory printed at startup.

Run `python -m unittest discover -s tests -v` for local tests without downloading checkpoints.
