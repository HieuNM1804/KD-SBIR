"""Student supervision from the seen class of each sketch-photo pair."""

import torch
from torch.nn import functional as F


def cosine_logits(queries, candidates, temperature):
    queries = F.normalize(queries.float(), dim=-1)
    candidates = F.normalize(candidates.float(), dim=-1)
    return (queries @ candidates.t()) / temperature


def multi_positive_loss(sketch, photo, labels, temperature=0.07):
    """Average log losses for matching photos, then average over sketches."""
    logits = cosine_logits(sketch, photo, temperature)
    log_probs = F.log_softmax(logits, dim=-1)
    # Each sketch is paired with a same-class photo, so the diagonal always
    # contributes and each row has at least one positive.
    positive = labels[:, None].eq(labels[None, :])
    per_sketch = -(log_probs * positive).sum(dim=1) / positive.sum(dim=1)
    return per_sketch.mean()


def loss_fn(args, features):
    photo, sketch, sketch_text, photo_text, labels = features
    labels = labels.to(device=photo.device, dtype=torch.long)
    domain = modality = torch.zeros((), device=photo.device)
    if args.lambda_domain > 0:
        domain = multi_positive_loss(sketch, photo, labels, args.kd_temperature)
    if args.lambda_modality > 0:
        photo_logits = cosine_logits(photo, photo_text, args.photo_text_kd_temperature)
        sketch_logits = cosine_logits(sketch, sketch_text, args.sketch_text_kd_temperature)
        modality = F.cross_entropy(photo_logits, labels) + F.cross_entropy(
            sketch_logits, labels
        )

    total = args.lambda_domain * domain + args.lambda_modality * modality
    return total, {"domain_ce": domain, "modality_ce": modality}
