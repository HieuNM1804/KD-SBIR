"""Distill fresh students from snapshots of one continuous teacher trajectory."""
from src.train import build_parser, parse_args, seed_everything, seed_worker

import hashlib
import math
from pathlib import Path
import sys
from time import monotonic

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data_config import UNSEEN_CLASSES
from src.dataset import TrainDataset, TeacherFeatureDataset, WorkerInvariantSampler, image_paths
from src.losses import loss_fn
from src.image_cache import normalization_table, to_device
from src.model import CustomCLIP, _build_teacher_prompts, _load_clip_model, _load_teacher, encode_teacher_text
from src.sweep_report import SweepReport
from src.teacher_retrieval import retrieval_metrics
from src.teacher_training import train_teacher_prompts


POINTS = ("pretrained", "init", "10", "25", "50", "75", "100")


def sweep_args(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir="teacher_sweep", lr=0.11, momentum=0.95, epochs=5)
    parser.add_argument("--points", nargs="+", choices=POINTS, default=list(POINTS),
                        help="Optional subset. init means random teacher prompts before training.")
    args = parse_args(argv, parser=parser)
    if args.teacher_pretrain_epochs != 1:
        parser.error("The adaptation sweep uses exactly one teacher epoch")
    if len(set(args.points)) != len(args.points):
        parser.error("Duplicate sweep point")
    args.points = [p for p in POINTS if p in args.points]
    if args.max_size != 224 or args.prompt_depth > 12:
        parser.error("ViT-B/32 expects 224px images and prompt depth 1 through 12")
    if args.kd_temperature <= 0 or not all(math.isfinite(x) for x in vars(args).values()
                                           if isinstance(x, float)):
        parser.error("Expected finite hyperparameters and positive temperatures")
    return args


def make_plan(points, total):
    """Round fractions to the nearest full minibatch, breaking halves upward."""
    if total < 1:
        raise ValueError("Teacher adaptation needs at least one full minibatch")
    plan = {}
    for name in points:
        percent = None if name == "pretrained" else (0 if name == "init" else int(name))
        step = 0 if not percent else max(1, (percent * total + 50) // 100)
        plan[name] = dict(point=name, percent=percent, step=step, total_batches=total)
    return plan


def capture(args, teacher, prompts, train, plan):
    """Copy only small prompt tensors to CPU. Never pause SGD for evaluation."""
    snapshots = {}

    def observe(step, updates, skipped):
        for name, point in plan.items():
            if step != point["step"]:
                continue
            point.update(sgd_updates=updates, skipped_single_class=skipped,
                         skipped_amp=step - skipped - updates)
            if name != "pretrained":
                snapshots[name] = {k: v.detach().to("cpu", copy=True)
                                   for k, v in prompts.state_dict().items()}
            print(f"[Snapshot] {name} | batch={step} | SGD updates={updates}", flush=True)

    observe(0, 0, 0)
    stats = None
    if any(p["step"] for p in plan.values()):
        stats = train_teacher_prompts(args, teacher, prompts, train, args.workers, args.progress,
                                      on_batch_end=observe)
    if set(snapshots) != set(plan) - {"pretrained"}:
        raise RuntimeError("Incomplete teacher trajectory")
    prompts.eval().requires_grad_(False)
    return snapshots, stats


def loader(args, data, training=False):
    return DataLoader(
        data, batch_size=args.batch_size if training else args.test_batch_size,
        sampler=WorkerInvariantSampler(data, args.seed) if training else None,
        drop_last=training, generator=torch.Generator().manual_seed(args.seed),
        num_workers=args.workers, worker_init_fn=seed_worker,
        persistent_workers=args.workers > 0, pin_memory=torch.cuda.is_available(),
        prefetch_factor=1 if args.workers else None,
        # A spawned training process would otherwise spawn its CPU-only loader
        # workers as well and import the full training stack in each worker.
        multiprocessing_context="fork" if sys.platform == "linux" and args.workers else None,
    )


class Evaluation:
    """Encode the two disjoint splits in file order and rank each gallery separately."""

    def __init__(self, args, train):
        self.args = args
        self.classes = {"seen": train.all_categories, "unseen": UNSEEN_CLASSES[args.dataset]}
        self.labels = {"seen": {}, "unseen": {}}
        self.skip_seen = getattr(args, "skip_seen_eval", False)
        self.datasets = {}
        self.loaders = {}
        self.counts = {}
        for mode, seen_paths in (("sketch", train.all_sketches_path), ("photo", train.all_photo_paths)):
            paths = []
            for split, names in self.classes.items():
                files = seen_paths if split == "seen" else [
                    path for name in names for path in image_paths(args.root, mode, name)
                ]
                ids = {name: i for i, name in enumerate(names)}
                self.labels[split][mode] = torch.tensor([ids[Path(p).parent.name] for p in files])
                if split != "seen" or not self.skip_seen:
                    paths.extend(files)
            self.datasets[mode] = TeacherFeatureDataset(paths, args.max_size)
        for split, labels in self.labels.items():
            self.counts[split] = dict(classes=len(self.classes[split]), sketches=len(labels["sketch"]),
                                      photos=len(labels["photo"]))
            print(f"[{split}] {self.counts[split]}", flush=True)

    @torch.no_grad()
    def measure(self, encode, device, tag, *, teacher=False):
        args = self.args
        features = {"seen": {}, "unseen": {}}
        if not self.loaders:
            self.loaders = {mode: loader(args, data) for mode, data in self.datasets.items()}
        table = normalization_table(device) if self.datasets["sketch"].cache is not None else None
        for mode, batches in self.loaders.items():
            blocks = []
            for images in tqdm(batches, desc=f"{tag} {mode}", disable=not args.progress):
                output = encode(to_device(images, device, table), mode)
                blocks.append(output.half().cpu() if teacher else output.cpu())
            n = 0 if self.skip_seen else len(self.labels["seen"][mode])
            bank = torch.cat(blocks)
            features["seen"][mode] = bank[:n]
            features["unseen"][mode] = bank[n:]
        result = {}
        for split, labels in self.labels.items():
            if self.skip_seen and split == "seen":
                continue
            scores = retrieval_metrics(
                features[split]["sketch"], features[split]["photo"].to(device),
                labels["sketch"], labels["photo"], args.dataset, args.retrieval_chunk_size, args.progress,
            )
            result[split] = scores
            print(f"[{tag} {split}] mAP@{scores['map_at']}={scores['mAP']:.6f} | "
                  f"P@{scores['p_at']}={scores['precision']:.6f}", flush=True)
        return result, features["seen"] if teacher else None


def fit_student(args, point, data, text, evaluation, report, device, *, objective=None, use_teacher=True):
    seed_everything(args.seed)
    batches = loader(args, data, training=True)
    table = normalization_table(device) if data.cache is not None else None
    model = CustomCLIP(args, _load_clip_model(args.backbone), data.all_categories,
                       teacher=None, teacher_text=text, use_teacher=use_teacher).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    digest = hashlib.sha256()
    for param in params:
        digest.update(param.detach().cpu().numpy().tobytes())
    report.check_initialization(digest.hexdigest(), args.prompt_depth)
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    for epoch in range(1, args.epochs + 1):
        tag = f"Student {point} epoch {epoch}"
        model.train()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        parallel = getattr(args, "gpus", 1) > 1
        started = monotonic()
        for step, batch in enumerate(tqdm(batches, desc=tag, disable=not args.progress or parallel), 1):
            optimizer.zero_grad(set_to_none=True)
            inputs = tuple(to_device(x, device, table) for x in batch)
            features = model(inputs)
            if objective is None:
                loss, parts = loss_fn(args, features)
                domain, modality = parts["domain_kd"], parts["modality_kd"]
            else:
                domain, modality = objective(args, features, inputs[-1])
                loss = args.lambda_domain * domain + args.lambda_modality * modality
            loss.backward()
            optimizer.step()
            totals += torch.stack([loss, domain, modality]).detach()
            if parallel and args.progress and (step == 1 or step % 100 == 0 or step == len(batches)):
                avg = totals[0].item() / step
                print(f"[{device} {tag}] {step}/{len(batches)} | loss={avg:.4f} | "
                      f"{step / (monotonic() - started):.2f} batches/s", flush=True)
        loss, cd, cm = (totals / len(batches)).tolist()
        if not all(map(math.isfinite, (loss, cd, cm))):
            raise FloatingPointError(f"Invalid loss at {tag}")
        stats = dict(loss=loss, cd=cd, cm=cm, lr=optimizer.param_groups[0]["lr"], steps=len(batches))
        print(f"[{tag}] loss={loss:.6f} | CD={cd:.6f} | CM={cm:.6f}", flush=True)
        scheduler.step()
        model.eval()
        scores, _ = evaluation.measure(model.encode_student_image, device, tag)
        report.record(point, epoch, scores, stats)


def run(args, device):
    seed_everything(args.seed)
    data = TrainDataset(args)
    if len(data.all_categories) < 2 or len(data) < args.batch_size:
        raise ValueError("Need two or more seen classes and a full student batch")
    evaluation = Evaluation(args, data)
    plan = make_plan(args.points, len(data) // args.teacher_pretrain_batch_size)
    report = SweepReport(args, plan, evaluation, device)
    teacher = _load_teacher(args)
    prompts = _build_teacher_prompts(args, teacher)
    snapshots, report.training = capture(args, teacher, prompts, data, plan)
    text = encode_teacher_text(teacher, data.all_categories) if args.lambda_modality else None
    teacher_dtype = teacher.visual.conv1.weight.dtype
    for name in plan:
        if name != "pretrained":
            prompts.load_state_dict(snapshots[name])

        def encode(images, mode):
            images = images.to(dtype=teacher_dtype)
            if name == "pretrained":
                return teacher.encode_image(images)
            return prompts(images, mode)

        scores, bank = evaluation.measure(encode, device, f"Teacher {name}", teacher=True)
        report.record(name, 0, scores)
        data.set_teacher_features(bank["sketch"], bank["photo"])
        fit_student(args, name, data, text, evaluation, report, device)
        data.teacher_sketch_features = data.teacher_photo_features = None
        del bank
    report.finish()
    return report


if __name__ == "__main__":
    options = sweep_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime for the adaptation sweep")
    run(options, torch.device("cuda"))
