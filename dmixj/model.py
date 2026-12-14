"""Grouped straight-through band selector, DMIX decoder and the inherited 3D convolutional autoencoder."""
import torch
from torch import nn


class DMIX(nn.Module):
    """1x1 spectral-mixing convolution, two residual 3x3 spatial blocks, 1x1 projection back to L bands."""

    def __init__(self, L, hidden=64):
        super().__init__()
        self.inp = nn.Conv2d(L, hidden, 1)
        self.act = nn.GELU()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, hidden, 3, padding=1))
            for _ in range(2)])
        self.out = nn.Conv2d(hidden, L, 1)

    def forward(self, x5):
        h = self.act(self.inp(x5[:, 0]))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)[:, None]


def cae3d(kernels, channels=(4, 8)):
    k1, k2 = kernels
    c1, c2 = channels
    return nn.Sequential(
        nn.Conv3d(1, c1, (k1, 3, 3)), nn.BatchNorm3d(c1), nn.ReLU(),
        nn.Conv3d(c1, c2, (k2, 3, 3)), nn.BatchNorm3d(c2), nn.ReLU(),
        nn.ConvTranspose3d(c2, c1, (k2, 3, 3)), nn.BatchNorm3d(c1), nn.ReLU(),
        nn.ConvTranspose3d(c1, 1, (k1, 3, 3)), nn.BatchNorm3d(1))


IP_CAE_KERNELS = (58, 65)


def inherited_cae(kernels):
    """Freshly initialised 3D CAE with the parameter-initialisation order of the original reference network.

    The reference network constructs six Transformer encoder layers and an IP-sized CAE before any
    dataset-specific CAE; they are built here only so that the random-number stream, and therefore
    the CAE initialisation, matches the reported 3D-CAE decoder ablation.
    """
    nn.ModuleList([nn.TransformerEncoderLayer(64, 8, 128, dropout=0.0, activation='relu', batch_first=True, norm_first=False)
                   for _ in range(6)])
    cae = cae3d(IP_CAE_KERNELS)
    if tuple(kernels) != IP_CAE_KERNELS:
        cae = cae3d(kernels)
    return cae


class BandSelector(nn.Module):
    """Scene-level trainable band logits and a decoder that sees only the masked input."""

    def __init__(self, decoder, L, seed):
        super().__init__()
        self.decoder = decoder
        g = torch.Generator().manual_seed(seed + 9000)
        self.logits = nn.Parameter(torch.randn(L, generator=g) * .02)

    def reconstruct(self, x, mask):
        return self.decoder(x * mask[None, None, :, None, None])


def grouped_mask(z, tau, groups):
    """Straight-through mask: hard one-hot argmax per contiguous group, softmax(z / tau) gradient."""
    parts = []
    for g in groups:
        zz = z[g]
        soft = torch.softmax(zz / tau, dim=0)
        hard = torch.zeros_like(soft)
        hard[torch.argmax(zz)] = 1
        parts.append(hard + (soft - soft.detach()))
    return torch.cat(parts)


def deployed(logits, groups):
    """Deterministic subset: per-group argmax of the trained logits, sorted."""
    return sorted(int(g[int(torch.argmax(logits[g]))]) for g in groups)
