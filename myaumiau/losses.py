"""FP32 sums over valid next-token positions."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Batch:
    ids: torch.Tensor
    attention: torch.Tensor
    count: int


def collate(rows, pad_id, device):
    sequences = [row["ids"] for row in rows]
    width = max(map(len, sequences))
    ids = [row + [pad_id] * (width - len(row)) for row in sequences]
    mask = [[True] * len(row) + [False] * (width - len(row)) for row in sequences]
    return Batch(torch.tensor(ids, device=device), torch.tensor(mask, device=device),
                 sum(len(row) - 1 for row in sequences))


def causal_view(logits, batch):
    mask = batch.attention[:, 1:] & batch.attention[:, :-1]
    if batch.ids.size(0) == 1 and batch.count == batch.ids.size(1) - 1:
        return logits[0, :-1], batch.ids[0, 1:]
    return logits[:, :-1][mask], batch.ids[:, 1:][mask]


def support_logits(logits, support):
    if isinstance(support, slice):
        return logits[..., support]
    return logits.index_select(-1, support)


def token_sums(student_logits, batch, teacher_logits=None, temperature=None, support=None):
    student, targets = causal_view(student_logits, batch)
    ce = F.cross_entropy(student.float(), targets, reduction="sum")
    if teacher_logits is None:
        return ce, None
    teacher, _ = causal_view(teacher_logits.detach(), batch)
    student_log = F.log_softmax(support_logits(student, support).float() / temperature, dim=-1)
    with torch.no_grad():
        teacher_log = F.log_softmax(support_logits(teacher, support).float() / temperature, dim=-1)
    return ce, F.kl_div(student_log, teacher_log, reduction="sum", log_target=True)


def objective(ce, kl, count, temperature=None, alpha=0.5):
    if kl is None:
        return ce / count
    return (alpha * ce + (1 - alpha) * temperature**2 * kl) / count


def entropy_sums(logits, batch, temperatures, support):
    selected, _ = causal_view(logits, batch)
    selected = support_logits(selected, support).float()
    totals = {}
    for temperature in temperatures:
        log_prob = F.log_softmax(selected / temperature, dim=-1)
        totals[str(temperature)] = -(log_prob.exp() * log_prob).sum().item()
    return totals
