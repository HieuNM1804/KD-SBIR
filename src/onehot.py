"""Student supervision from sketch-photo pairs and seen class labels."""

import torch
from torch.nn import functional as F


def cosine_logits(queries, candidates, temperature):
    queries = F.normalize(queries.float(), dim=-1)
    candidates = F.normalize(candidates.float(), dim=-1)
    return (queries @ candidates.t()) / temperature


def one_hot_pair_loss(sketch, photo, temperature=0.07):
    """Use only the paired photo at the same batch index for each sketch."""
    logits = cosine_logits(sketch, photo, temperature)
    if logits.size(0) != logits.size(1):
        raise ValueError("Expected one photo per sketch in batch order.")
    # Class indices for CE encode the diagonal one-hot target without a dense mask.
    targets = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, targets)


def loss_fn(args, features):
    photo, sketch, sketch_text, photo_text, labels = features
    labels = labels.to(device=photo.device, dtype=torch.long)
    domain = modality = torch.zeros((), device=photo.device)
    if args.lambda_domain > 0:
        domain = one_hot_pair_loss(sketch, photo, args.kd_temperature)
    if args.lambda_modality > 0:
        photo_logits = cosine_logits(photo, photo_text, args.photo_text_kd_temperature)
        sketch_logits = cosine_logits(sketch, sketch_text, args.sketch_text_kd_temperature)
        modality = F.cross_entropy(photo_logits, labels) + F.cross_entropy(
            sketch_logits, labels
        )

    total = args.lambda_domain * domain + args.lambda_modality * modality
    return total, {"domain_ce": domain, "modality_ce": modality}
