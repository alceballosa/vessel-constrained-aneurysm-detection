"""3D rotary position embedding with coupled axes (mixed RoPE, one random 3D direction per head)."""

import math

import torch
import torch.nn as nn


def init_3d_freqs(dim, num_heads, theta=10.0, scale=1.0):
    """Per-head frequencies, shape (3, num_heads, dim // 2).

    `scale` multiplies the whole spectrum, which is the same as scaling the coordinates:
    with coordinates in mm, scale = 1 / spacing gives the spectrum of voxel coordinates.
    """
    mag = scale / (theta ** (torch.arange(0, dim, 2).float() / dim))
    fd, fh, fw = [], [], []
    for _ in range(num_heads):
        azimuth = torch.rand(1) * 2 * math.pi
        elevation = torch.rand(1) * math.pi - math.pi / 2
        cos_el = torch.cos(elevation)
        fd.append(mag * torch.cos(azimuth) * cos_el)
        fh.append(mag * torch.sin(azimuth) * cos_el)
        fw.append(mag * torch.sin(elevation))
    return torch.stack([torch.stack(fd), torch.stack(fh), torch.stack(fw)])


def compute_mixed_cis_3d(freqs, coords):
    """Complex rotations exp(i * <f, p>) for coords (B, N, 3) -> (B, heads, N, dim // 2)."""
    with torch.amp.autocast("cuda", enabled=False):
        freqs = freqs.float()
        coords = coords.float()
        phase = sum(coords[..., a, None, None] * freqs[a] for a in range(3))
        phase = phase.permute(0, 2, 1, 3)
        return torch.polar(torch.ones_like(phase), phase)


def apply_rotary_emb(q, k, freqs_cis_q, freqs_cis_k=None):
    """Rotate q (B, H, Tq, Dh) and k (B, H, Tk, Dh) by their complex frequencies."""
    if freqs_cis_k is None:
        freqs_cis_k = freqs_cis_q
    dtype = q.dtype
    q_ = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_ = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    if freqs_cis_q.dim() == 3:
        freqs_cis_q = freqs_cis_q.unsqueeze(0)
    if freqs_cis_k.dim() == 3:
        freqs_cis_k = freqs_cis_k.unsqueeze(0)
    q_out = torch.view_as_real(q_ * freqs_cis_q).flatten(-2)
    k_out = torch.view_as_real(k_ * freqs_cis_k).flatten(-2)
    return q_out.to(dtype), k_out.to(dtype)


class RotaryEmbedding3D(nn.Module):
    """Learnable per-head 3D frequencies; forward maps coordinates (B, T, 3) to complex rotations."""

    def __init__(self, head_dim, num_heads, theta=10.0, freq_scale=1.0):
        super().__init__()
        self.freqs = nn.Parameter(init_3d_freqs(head_dim, num_heads, theta, freq_scale))

    def forward(self, coords):
        squeeze = coords.dim() == 2
        if squeeze:
            coords = coords.unsqueeze(0)
        cis = compute_mixed_cis_3d(self.freqs, coords)
        return cis.squeeze(0) if squeeze else cis
