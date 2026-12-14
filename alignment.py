"""Differentiable SiT-to-teacher feature alignment."""
from math import isqrt
import torch
from torch import nn
from torch.nn import functional as F


class Projector(nn.Module):
    def __init__(self, student_dim, teacher_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(student_dim, teacher_dim), nn.SiLU(), nn.Linear(teacher_dim, teacher_dim))

    def forward(self, x):
        return self.mlp(x)


def alignment_loss(projected, teacher_tokens):
    if projected.ndim != 3 or teacher_tokens.ndim != 3:
        raise ValueError('Expected (batch, tokens, features) tensors')
    if projected.shape[0] != teacher_tokens.shape[0] or projected.shape[2] != teacher_tokens.shape[2]:
        raise ValueError('Batch and feature widths must match after projection')
    if projected.shape[1] != teacher_tokens.shape[1]:
        student_side, teacher_side = isqrt(projected.shape[1]), isqrt(teacher_tokens.shape[1])
        if student_side ** 2 != projected.shape[1] or teacher_side ** 2 != teacher_tokens.shape[1]:
            raise ValueError('Token interpolation requires square spatial grids')
        teacher_tokens = teacher_tokens.transpose(1, 2).reshape(-1, teacher_tokens.shape[2], teacher_side, teacher_side)
        teacher_tokens = F.interpolate(teacher_tokens, size=(student_side, student_side), mode='bilinear', align_corners=False)
        teacher_tokens = teacher_tokens.flatten(2).transpose(1, 2)
    return -(F.normalize(projected, dim=-1) * F.normalize(teacher_tokens.detach(), dim=-1)).sum(-1).mean()
