"""One-hot supervision for the teacher and symmetric KL for the student."""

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


def symmetric_kl(student_logits, teacher_logits):
    """Mean of KL(teacher || student) and KL(student || teacher), as in main."""
    log_s = student_logits.float().log_softmax(dim=1)
    log_t = teacher_logits.detach().float().log_softmax(dim=1)
    forward = F.kl_div(log_s, log_t.exp(), reduction="batchmean")
    reverse = (log_s.exp() * (log_s - log_t)).sum(dim=1).mean()
    return (forward + reverse) * 0.5


def distill(args, features, teacher_photos, teacher_sketches):
    """The two identical frozen text encoders have the same class features."""
    photos, sketches, sketch_text, photo_text, _ = features
    domain = modality = photos.new_zeros((), dtype=torch.float32)

    def match(student, teacher, candidates, teacher_candidates, temperature):
        return symmetric_kl(
            cosine_logits(student, candidates, temperature),
            cosine_logits(teacher, teacher_candidates, temperature),
        )

    if args.lambda_domain > 0:
        domain = match(sketches, teacher_sketches, photos, teacher_photos, args.kd_temperature)
    if args.lambda_modality > 0:
        modality = match(photos, teacher_photos, photo_text, photo_text, args.photo_text_kd_temperature)
        modality += match(sketches, teacher_sketches, sketch_text, sketch_text,
                          args.sketch_text_kd_temperature)
    total = args.lambda_domain * domain + args.lambda_modality * modality
    return total, {"domain_kd": domain, "modality_kd": modality}
