"""Compare aligned rows of KD logits. Each row is one seen sketch or photo."""
from itertools import combinations
import math

import torch
from torch.nn import functional as F


def prepare_rows(logits, ks):
    """Compute log probabilities, average ranks for ties, and exact top-K membership.

    A strictly positive temperature and the softmax preserve logit order. Rank
    logits directly so finite precision underflow never creates probability ties.
    """
    x = logits.double()
    log_p = x.log_softmax(dim=-1)
    ordered, order = x.sort(dim=1, descending=True, stable=True)
    position = torch.arange(x.size(1), device=x.device).expand_as(order)
    # The first and last position of each contiguous equal-value run.
    boundary = ordered[:, 1:] != ordered[:, :-1]
    first = position.masked_fill(~F.pad(boundary, (1, 0), value=True), 0).cummax(1).values
    last = position.masked_fill(~F.pad(boundary, (0, 1), value=True), x.size(1))
    last = last.flip(1).cummin(1).values.flip(1)
    inverse = order.argsort(dim=1)
    ranks = (first + last).double().gather(1, inverse) * 0.5
    centered = ranks - (x.size(1) - 1) / 2
    valid = ordered[:, 0] != ordered[:, -1]
    return log_p, log_p.exp(), F.normalize(centered, dim=1), valid, [inverse < k for k in ks]


def pair_sums(left, right, ks):
    log_p, p, rank_p, valid_p, top_p = left
    log_q, q, rank_q, valid_q, top_q = right
    log_m = torch.logaddexp(log_p, log_q) - math.log(2)
    js = (p * (log_p - log_m) + q * (log_q - log_m)).sum(1) / (2 * math.log(2))
    valid = valid_p & valid_q
    rho = (rank_p * rank_q).sum(1).clamp(-1, 1)
    sums = [js.clamp(0, 1).sum(), rho.masked_fill(~valid, 0).sum(), valid.sum()]
    sums.extend((a & b).sum().double() / k for a, b, k in zip(top_p, top_q, ks))
    return torch.stack(sums)


@torch.inference_mode()
def compare(logits, branch, ks, device, rows_per_chunk=2048):
    """Aggregate each unordered pair on exactly the same rows, including the last chunk."""
    if len(logits) < 2:
        raise ValueError("Select at least two teachers")
    sample = next(iter(logits.values()))
    if sample.ndim != 2 or not len(sample) or rows_per_chunk < 1:
        raise ValueError("Expected nonempty row matrices and a positive chunk size")
    n, width = sample.shape
    if not ks or min(ks) < 1 or max(ks) > width:
        raise ValueError(f"Invalid Top-K for {width} candidates")
    for key, tensor in logits.items():
        if tensor.shape != sample.shape:
            raise ValueError(f"Different candidate or row counts for {key}")
    sums = {pair: torch.zeros(3 + len(ks), device=device, dtype=torch.float64)
            for pair in combinations(logits, 2)}
    for start in range(0, n, rows_per_chunk):
        rows = {key: prepare_rows(x[start:start + rows_per_chunk].to(device), ks)
                for key, x in logits.items()}
        for (a, b), total in sums.items():
            total.add_(pair_sums(rows[a], rows[b], ks))
        del rows
    records = []
    for (a, b), total in sums.items():
        js, rho, valid, *overlaps = total.tolist()
        if not math.isfinite(js):
            raise ValueError(f"Nonfinite KD distribution for {a} or {b} in {branch}")
        record = dict(branch=branch, teacher_a=a, teacher_b=b, rows=n, candidates=width,
                      jsd_bits=js / n, spearman=rho / valid if valid else None,
                      spearman_valid_rows=int(valid), spearman_undefined_rows=n - int(valid))
        record.update({f"top_{k}": value / n for k, value in zip(ks, overlaps)})
        records.append(record)
    return records
