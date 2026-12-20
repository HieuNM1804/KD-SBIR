"""Compare original KD with query-wise uniform and shuffled negative targets."""
from src.train import build_parser
from src.controls import compare_students, control_args

import torch
from torch.nn import functional as F


MODES = ("original", "uniform", "shuffled")


def arguments(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir="negative_controls")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--shuffle_seed", type=int, default=42,
                        help="Independent generator for per-row negative permutations")
    args = control_args(parser, argv)
    if len(set(args.modes)) != len(args.modes):
        parser.error("Repeated control mode")
    return args


@torch.no_grad()
def transform_targets(log_p, positive, mode, generator=None):
    """Hold every positive probability fixed and redistribute only negative mass."""
    if mode == "original":
        return log_p
    negative = ~positive
    if mode == "uniform":
        # Summing the negative probabilities in log space avoids cancellation
        # when almost all mass is on the positives.
        count = negative.sum(dim=1, keepdim=True)
        mass = log_p.masked_fill(positive, -torch.inf).logsumexp(dim=1, keepdim=True)
        value = mass - count.clamp_min(1).to(log_p.dtype).log()
    elif mode == "shuffled":
        # Random keys order the negative columns first, independently per row.
        keys = torch.rand(log_p.shape, device=log_p.device, dtype=torch.float64, generator=generator)
        order = keys.masked_fill_(positive, 2.).argsort(dim=1)
        rank = (negative.long().cumsum(1) - 1).clamp_min(0)
        value = log_p.gather(1, order.gather(1, rank))
    else:
        raise ValueError(mode)
    return torch.where(positive, log_p, value)


def log_distribution(a, b, temperature):
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    return F.log_softmax(a @ b.T / temperature, dim=1)


def make_objective(args, spec, device):
    mode = spec["mode"]
    if mode == "original":
        return None  # Use the unmodified loss_fn from the adaptation sweep.
    rng = torch.Generator(device=device).manual_seed(args.shuffle_seed)

    def match(sq, sc, tq, tc, temperature, positives):
        s = log_distribution(sq, sc, temperature)
        with torch.no_grad():
            t = transform_targets(log_distribution(tq, tc, temperature), positives, mode, rng)
        forward = F.kl_div(s, t.exp(), reduction="batchmean")
        reverse = (s.exp() * (s - t)).sum(1).mean()
        return 0.5 * (forward + reverse)

    def objective(cfg, features, labels):
        ph, sk, tph, tsk, _, st, pt, tst, tpt = features
        same_class = labels[:, None] == labels[None, :]
        correct = labels[:, None] == torch.arange(len(pt), device=labels.device)
        cd = match(sk, ph, tsk, tph, cfg.kd_temperature, same_class)
        photo = match(ph, pt, tph, tpt, cfg.photo_text_kd_temperature, correct)
        sketch = match(sk, st, tsk, tst, cfg.sketch_text_kd_temperature, correct)
        return cd, photo + sketch

    return objective


def run(args, device):
    plan = {mode: dict(point=mode, mode=mode, use_teacher=True, depth=args.prompt_depth,
                       reference=None if mode == "original" else "original")
            for mode in MODES if mode in args.modes}
    return compare_students(args, plan, make_objective, device)


if __name__ == "__main__":
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime")
    run(args, torch.device("cuda"))
