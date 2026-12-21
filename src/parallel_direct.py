"""Run independent students on two GPUs and keep a single parent-owned results ZIP."""
import copy
from queue import Empty

import torch
import torch.multiprocessing as mp

from clip import clip
from src.adaptation_sweep import fit_student


def partition(plan):
    """Pair shallow and deep runs so the default split is (3, 12) and (6, 9)."""
    groups = [[], []]
    for i, name in enumerate(sorted(plan, key=lambda key: plan[key]["depth"])):
        groups[int(i % 4 in (1, 2))].append(name)
    return groups


class WorkerReport:
    def __init__(self, queue):
        self.queue = queue

    def check_initialization(self, digest, depth):
        self.queue.put(("init", (digest, depth)))

    def record(self, point, epoch, scores, stats):
        self.queue.put(("epoch", (point, epoch, scores, stats)))


def _worker(rank, queue, args, groups, plan, data, evaluation):
    from src.depth_supervision import make_objective

    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    evaluation.args = copy.copy(args)
    evaluation.args.progress = False
    report = WorkerReport(queue)
    for name in groups[rank]:
        cfg = copy.copy(args)
        cfg.prompt_depth = plan[name]["depth"]
        print(f"[{device}] starting {name}", flush=True)
        fit_student(cfg, name, data, None, evaluation, report, device,
                    objective=make_objective(cfg, plan[name], device), use_teacher=False)


def collect_workers(report, worker, params):
    """Only small scalar records cross the queue. Propagate worker errors to Kaggle."""
    queue = mp.get_context("spawn").Queue()
    context = mp.spawn(worker, args=(queue, *params), nprocs=2, join=False)
    try:
        done = False
        while True:
            try:
                event, values = queue.get(timeout=0.25)
            except Empty:
                if done:
                    break
                done = context.join(timeout=0)
                continue
            if event == "init":
                report.check_initialization(*values)
            elif event == "epoch":
                report.record(*values)
            else:
                raise RuntimeError(f"Unknown GPU worker event: {event}")
    finally:
        for child in context.processes:
            if child.is_alive():
                child.terminate()
            child.join()
        queue.close()


def run_parallel(args, plan, data, evaluation, report):
    if any(spec["use_teacher"] for spec in plan.values()):
        raise ValueError("Parallel direct runs cannot contain KD")
    # Finish the download before either child attempts to load the same file.
    clip.download_model(args.backbone)
    groups = partition(plan)
    report.metadata["gpu_runs"] = []
    for rank, group in enumerate(groups):
        gpu = torch.cuda.get_device_name(rank)
        print(f"[GPU {rank}] {gpu} | {', '.join(group)}", flush=True)
        report.metadata["gpu_runs"].append(dict(device=rank, gpu=gpu, runs=group))
    collect_workers(report, _worker, (args, groups, plan, data, evaluation))
