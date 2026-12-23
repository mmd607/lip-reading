"""Visual speech recognition network: 3D-conv + ResNet-18 -> Conformer -> Transformer decoder.

A compact re-implementation of the Auto-AVSR video model (Ma et al., 2023;
https://github.com/mpc001/auto_avsr, Apache-2.0). Module names follow the published
checkpoint so its weights load with strict=True.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class VSRConfig:
    vocab: int = 5049
    dim: int = 768
    heads: int = 12
    ff: int = 3072
    enc_layers: int = 12
    dec_layers: int = 6
    kernel: int = 31
    dropout: float = 0.1


# ---------------------------------------------------------------- video front end


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )

    def forward(self, x):
        skip = x if self.downsample is None else self.downsample(x)
        x = F.silu(self.bn1(self.conv1(x)))
        return F.silu(self.bn2(self.conv2(x)) + skip)


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        cin = 64
        for i, cout in enumerate((64, 128, 256, 512), start=1):
            stride = 1 if i == 1 else 2
            setattr(self, f"layer{i}", nn.Sequential(BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)))
            cin = cout

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x.mean((2, 3))


class Frontend(nn.Module):
    """(B, T, 1, 88, 88) -> (B, T, 512); time resolution is kept."""

    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
        )
        self.trunk = Trunk()

    def forward(self, x):
        b, t = x.shape[:2]
        x = self.frontend3D(x.transpose(1, 2))
        x = x.transpose(1, 2).flatten(0, 1)
        return self.trunk(x).view(b, t, -1)


# ---------------------------------------------------------------- attention blocks


def layer_norm(dim: int) -> nn.LayerNorm:
    return nn.LayerNorm(dim, eps=1e-12)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h, self.dk = heads, dim // heads
        self.linear_q = nn.Linear(dim, dim)
        self.linear_k = nn.Linear(dim, dim)
        self.linear_v = nn.Linear(dim, dim)
        self.linear_out = nn.Linear(dim, dim)

    def split(self, x):
        return x.view(x.shape[0], -1, self.h, self.dk).transpose(1, 2)

    def merge(self, x):
        return self.linear_out(x.transpose(1, 2).flatten(2))

    def forward(self, q, kv, mask=None, causal=False):
        out = F.scaled_dot_product_attention(
            self.split(self.linear_q(q)),
            self.split(self.linear_k(kv)),
            self.split(self.linear_v(kv)),
            attn_mask=mask,
            is_causal=causal,
        )
        return self.merge(out)


class RelAttention(Attention):
    """Transformer-XL style relative position attention."""

    def __init__(self, dim: int, heads: int):
        super().__init__(dim, heads)
        self.linear_pos = nn.Linear(dim, dim, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(heads, self.dk))
        self.pos_bias_v = nn.Parameter(torch.zeros(heads, self.dk))

    @staticmethod
    def rel_shift(x):
        b, h, t, n = x.shape
        x = F.pad(x, (1, 0)).view(b, h, n + 1, t)
        return x[:, :, 1:].reshape(b, h, t, n)[..., : n // 2 + 1]

    def forward(self, x, pos, mask=None):
        q, k, v = (self.split(f(x)) for f in (self.linear_q, self.linear_k, self.linear_v))
        p = self.split(self.linear_pos(pos))
        content = (q + self.pos_bias_u[:, None]) @ k.transpose(-2, -1)
        position = self.rel_shift((q + self.pos_bias_v[:, None]) @ p.transpose(-2, -1))
        scores = ((content + position) / math.sqrt(self.dk)).float()
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        return self.merge(scores.softmax(-1).to(v.dtype) @ v)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.w_1 = nn.Linear(dim, hidden)
        self.w_2 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class ConvModule(nn.Module):
    def __init__(self, dim: int, kernel: int):
        super().__init__()
        # "cov" (sic) matches the parameter names in the published checkpoint.
        self.pointwise_cov1 = nn.Conv1d(dim, 2 * dim, 1)
        self.depthwise_conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.BatchNorm1d(dim)
        self.pointwise_cov2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x):
        x = F.glu(self.pointwise_cov1(x.transpose(1, 2)), dim=1)
        x = F.silu(self.norm(self.depthwise_conv(x)))
        return self.pointwise_cov2(x).transpose(1, 2)


class EncoderLayer(nn.Module):
    def __init__(self, c: VSRConfig):
        super().__init__()
        self.self_attn = RelAttention(c.dim, c.heads)
        self.feed_forward = FeedForward(c.dim, c.ff, c.dropout)
        self.feed_forward_macaron = FeedForward(c.dim, c.ff, c.dropout)
        self.conv_module = ConvModule(c.dim, c.kernel)
        for name in ("norm_ff", "norm_mha", "norm_ff_macaron", "norm_conv", "norm_final"):
            setattr(self, name, layer_norm(c.dim))
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, pos, mask):
        x = x + 0.5 * self.dropout(self.feed_forward_macaron(self.norm_ff_macaron(x)))
        x = x + self.dropout(self.self_attn(self.norm_mha(x), pos, mask))
        x = x + self.dropout(self.conv_module(self.norm_conv(x)))
        x = x + 0.5 * self.dropout(self.feed_forward(self.norm_ff(x)))
        return self.norm_final(x)


def sinusoid(positions: torch.Tensor, dim: int) -> torch.Tensor:
    div = torch.exp(torch.arange(0, dim, 2, device=positions.device) * -(math.log(10000.0) / dim))
    angle = positions.float()[:, None] * div
    return torch.stack((angle.sin(), angle.cos()), -1).flatten(1)


class Encoder(nn.Module):
    def __init__(self, c: VSRConfig):
        super().__init__()
        self.dim = c.dim
        self.frontend = Frontend()
        self.embed = nn.Sequential(nn.Linear(512, c.dim))
        self.encoders = nn.ModuleList(EncoderLayer(c) for _ in range(c.enc_layers))
        self.after_norm = layer_norm(c.dim)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, video, lengths=None):
        x = self.embed(self.frontend(video)) * math.sqrt(self.dim)
        t = x.shape[1]
        # Offsets run from +(t-1) (far past) down to -(t-1) (far future).
        pos = sinusoid(torch.arange(t - 1, -t, -1, device=x.device), self.dim)[None].to(x.dtype)
        x, pos = self.dropout(x), self.dropout(pos)
        mask = None
        if lengths is not None:
            mask = (torch.arange(t, device=x.device)[None] < lengths[:, None])[:, None, None]
        for layer in self.encoders:
            x = layer(x, pos, mask)
        return self.after_norm(x), mask


class DecoderLayer(nn.Module):
    def __init__(self, c: VSRConfig):
        super().__init__()
        self.self_attn = Attention(c.dim, c.heads)
        self.src_attn = Attention(c.dim, c.heads)
        self.feed_forward = FeedForward(c.dim, c.ff, c.dropout)
        self.norm1, self.norm2, self.norm3 = (layer_norm(c.dim) for _ in range(3))
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, memory, memory_mask=None, cache=None):
        """With `cache` (previous normalised inputs) only the newest position is computed."""
        h = self.norm1(x)
        context = h if cache is None else torch.cat((cache, h), 1)
        x = x + self.dropout(self.self_attn(h, context, causal=cache is None))
        x = x + self.dropout(self.src_attn(self.norm2(x), memory, memory_mask))
        x = x + self.dropout(self.feed_forward(self.norm3(x)))
        return x, context


class Decoder(nn.Module):
    def __init__(self, c: VSRConfig):
        super().__init__()
        self.dim = c.dim
        self.embed = nn.Sequential(nn.Embedding(c.vocab, c.dim))
        self.decoders = nn.ModuleList(DecoderLayer(c) for _ in range(c.dec_layers))
        self.after_norm = layer_norm(c.dim)
        self.output_layer = nn.Linear(c.dim, c.vocab)
        self.dropout = nn.Dropout(c.dropout)

    def embed_tokens(self, ids, start=0):
        pos = sinusoid(torch.arange(start, start + ids.shape[1], device=ids.device), self.dim)
        x = self.embed(ids) * math.sqrt(self.dim)
        return self.dropout(x + pos.to(x.dtype))

    def forward(self, ids, memory, memory_mask=None):
        x = self.embed_tokens(ids)
        for layer in self.decoders:
            x, _ = layer(x, memory, memory_mask)
        return self.output_layer(self.after_norm(x))

    def step(self, last_ids, position, memory, caches):
        """One incremental step. caches: list of (B, position, dim) tensors, or None at start."""
        x = self.embed_tokens(last_ids[:, None], position)
        if caches is None:
            caches = [x.new_zeros(x.shape[0], 0, self.dim)] * len(self.decoders)
        new = []
        for layer, cache in zip(self.decoders, caches):
            x, context = layer(x, memory, cache=cache)
            new.append(context)
        return self.output_layer(self.after_norm(x[:, -1])), new


class CTCHead(nn.Module):
    def __init__(self, c: VSRConfig):
        super().__init__()
        self.ctc_lo = nn.Linear(c.dim, c.vocab)

    def forward(self, x):
        return self.ctc_lo(x).float().log_softmax(-1)


class LipReader(nn.Module):
    BLANK = 0
    IGNORE = -1

    def __init__(self, config: VSRConfig | None = None):
        super().__init__()
        self.config = c = config or VSRConfig()
        self.sos = self.eos = c.vocab - 1
        self.encoder = Encoder(c)
        self.decoder = Decoder(c)
        self.ctc = CTCHead(c)

    def forward(self, video, lengths, targets, ctc_weight=0.1, smoothing=0.1):
        """Joint CTC / attention training loss. targets: (B, L) padded with IGNORE."""
        return self.loss(*self.encoder(video, lengths), lengths, targets, ctc_weight, smoothing)

    def loss(self, memory, mask, lengths, targets, ctc_weight=0.1, smoothing=0.1):
        logp = self.ctc(memory).transpose(0, 1)
        target_len = (targets != self.IGNORE).sum(1)
        flat = targets[targets != self.IGNORE]
        ctc = F.ctc_loss(logp, flat, lengths, target_len, self.BLANK, "sum", True) / len(memory)

        ids_in = F.pad(targets.masked_fill(targets == self.IGNORE, self.eos), (1, 0), value=self.sos)
        ids_out = F.pad(targets, (0, 1), value=self.IGNORE)
        ids_out[torch.arange(len(memory)), target_len] = self.eos
        logits = self.decoder(ids_in, memory, mask).float()
        att = F.cross_entropy(
            logits.transpose(1, 2), ids_out, ignore_index=self.IGNORE, reduction="sum", label_smoothing=smoothing
        ) / len(memory)
        return ctc_weight * ctc + (1 - ctc_weight) * att


# ---------------------------------------------------------------- weights


def read_safetensors(path: str | Path):
    """Yield (name, tensor) from a .safetensors file: JSON header, then raw little-endian data."""
    dtypes = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    path = Path(path)
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    data = np.memmap(path, np.uint8, "r", offset=8 + size)
    for name, info in header.items():
        if name != "__metadata__":
            a, b = info["data_offsets"]
            array = np.frombuffer(data[a:b].tobytes(), dtypes[info["dtype"]])
            yield name, torch.from_numpy(array.copy()).view(info["shape"])


def load_pretrained(path: str | Path, device="cpu", dtype=torch.float32) -> LipReader:
    with torch.device("meta"):
        model = LipReader()
    state = {
        k.removeprefix("vsr."): v.to(dtype) if v.is_floating_point() else v for k, v in read_safetensors(path)
    }
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()
