"""Batched kernel functions k(x, y) for inputs of shape (B, N, D) and (B, M, D) -> (B, N, M).

Distances are normalised by the feature dimension D, as in DGPNet.
"""
import math

import torch
import torch.nn as nn


def _as_param(value, trainable):
    if isinstance(value, nn.Parameter):
        return value
    value = torch.as_tensor(value, dtype=torch.float32)
    return nn.Parameter(value) if trainable else value


class KernelBase(nn.Module):
    def __add__(self, other):
        return AdditiveKernels(self, other)

    def __mul__(self, other):
        return MultiplicativeKernels(self, other)


class AdditiveKernels(KernelBase):
    def __init__(self, k1, k2):
        super().__init__()
        self.k1 = k1
        self.k2 = k2

    def forward(self, x, y):
        return self.k1(x, y) + self.k2(x, y)


class MultiplicativeKernels(KernelBase):
    def __init__(self, k1, k2):
        super().__init__()
        self.k1 = k1
        self.k2 = k2

    def forward(self, x, y):
        return self.k1(x, y) * self.k2(x, y)


class RBF(KernelBase):
    """k(x, y) = s^2 exp(-||x - y||^2 / (2 l^2 D)).

    ``length`` and ``scale`` may be ``nn.Parameter`` objects owned by the GP layer, in which
    case they are shared with it (this is how ESGP makes the kernel learnable, DKL-F).
    """

    def __init__(self, length=1., scale=1., trainable=False):
        super().__init__()
        self.length = _as_param(length, trainable)
        self.scale = _as_param(scale, trainable)

    def forward(self, x, y):
        D = x.shape[-1]
        return self.scale ** 2 * torch.exp(-torch.cdist(x, y, p=2.0) ** 2 / (2 * self.length ** 2 * D))

    def __str__(self):
        return "RBF-kernel"


class Laplace(KernelBase):
    """k(x, y) = s^2 exp(-||x - y|| / (l sqrt(D)))."""

    def __init__(self, length=1., scale=1., trainable=False):
        super().__init__()
        self.length = _as_param(length, trainable)
        self.scale = _as_param(scale, trainable)

    def forward(self, x, y):
        D = x.shape[-1]
        return self.scale ** 2 * torch.exp(-torch.cdist(x, y, p=2.0) / (self.length * math.sqrt(D)))

    def __str__(self):
        return "Laplace-kernel"


class LinearKernel(KernelBase):
    """k(x, y) = s^2 <x, y>."""

    def __init__(self, scale=1., trainable=False):
        super().__init__()
        self.scale = _as_param(scale, trainable)

    def forward(self, x, y):
        return self.scale ** 2 * torch.einsum('bnd,bmd->bnm', x, y)

    def __str__(self):
        return "linear-kernel"
