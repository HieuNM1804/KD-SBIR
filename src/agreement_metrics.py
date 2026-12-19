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


def shuffled_jsd_change(p, q, positive):
    """Expected JSD in bits after a uniform negative permutation, minus original.

    Permuting q preserves H(q), so only H((p + q) / 2) changes. With m
    negatives each of the m² cross-pairs contributes with probability 1/m.
    Positive entries stay fixed. The same expectation holds for independent
    uniform permutations of both teachers.
    """
    count = (~positive).sum(dim=1)
    original = torch.special.entr((p + q) * 0.5).masked_fill_(positive, 0).sum(dim=1)
    mix = (p.unsqueeze(2) + q.unsqueeze(1)).mul_(0.5)
    torch.special.entr(mix, out=mix)  # includes the continuous limit at zero
    mix.masked_fill_(positive.unsqueeze(1), 0)
    cross_sum = mix.sum(dim=2).masked_fill_(positive, 0).sum(dim=1)
    change = (cross_sum / count.clamp_min(1) - original) / math.log(2)
    return change.masked_fill_(count < 2, 0)


def pair_sums(left, right, ks, positive=None):
    log_p, p, rank_p, valid_p, top_p = left
    log_q, q, rank_q, valid_q, top_q = right
    log_m = torch.logaddexp(log_p, log_q) - math.log(2)
    js = (p * (log_p - log_m) + q * (log_q - log_m)).sum(1) / (2 * math.log(2))
    valid = valid_p & valid_q
    rho = (rank_p * rank_q).sum(1).clamp(-1, 1)
    sums = [js.clamp(0, 1).sum(), rho.masked_fill(~valid, 0).sum(), valid.sum()]
    sums.extend((a & b).sum().double() / k for a, b, k in zip(top_p, top_q, ks))
    if positive is not None:
        sums.append((js + shuffled_jsd_change(p, q, positive)).clamp(0, 1).sum())
    return torch.stack(sums)


@torch.inference_mode()
def compare(logits, branch, ks, device, rows_per_chunk=2048, *, positive_mask=None):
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
    if positive_mask is not None:
        if positive_mask.shape != sample.shape or positive_mask.dtype != torch.bool:
            raise ValueError("Expected a boolean positive mask aligned with the logits")
        # Keep the FP64 cross-pair tensor within 64 MiB for all dataset widths.
        rows_per_chunk = min(rows_per_chunk, max(1, (8 * 1024**2) // (width * width)))
    metrics = 3 + len(ks) + int(positive_mask is not None)
    sums = {pair: torch.zeros(metrics, device=device, dtype=torch.float64)
            for pair in combinations(logits, 2)}
    for start in range(0, n, rows_per_chunk):
        mask = None if positive_mask is None else positive_mask[start:start + rows_per_chunk].to(device)
        rows = {key: prepare_rows(x[start:start + rows_per_chunk].to(device), ks)
                for key, x in logits.items()}
        for (a, b), total in sums.items():
            total.add_(pair_sums(rows[a], rows[b], ks, mask))
        del rows
    records = []
    for (a, b), total in sums.items():
        values = total.tolist()
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Nonfinite KD distribution for {a} or {b} in {branch}")
        js, rho, valid, *overlaps = values
        record = dict(branch=branch, teacher_a=a, teacher_b=b, rows=n, candidates=width,
                      jsd_bits=js / n, spearman=rho / valid if valid else None,
                      spearman_valid_rows=int(valid), spearman_undefined_rows=n - int(valid))
        if positive_mask is not None:
            record["jsd_shuffled_bits"] = overlaps.pop() / n
            record["jsd_delta_bits"] = record["jsd_shuffled_bits"] - record["jsd_bits"]
        record.update({f"top_{k}": value / n for k, value in zip(ks, overlaps)})
        records.append(record)
    return records
