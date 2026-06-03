from __future__ import annotations

from typing import Optional

import torch as th
import torch.nn as nn
import torch.nn.functional as F

try:
    from x_transformers.x_transformers import apply_rotary_pos_emb as _xt_apply_rotary_pos_emb
except ImportError:
    _xt_apply_rotary_pos_emb = None


def apply_rotary_pos_emb(t: th.Tensor, freqs: th.Tensor, scale: float | th.Tensor = 1.0) -> th.Tensor:
    if _xt_apply_rotary_pos_emb is not None:
        if freqs.ndim == 2:
            freqs = freqs.unsqueeze(0)
        try:
            return _xt_apply_rotary_pos_emb(t, freqs, scale=scale)
        except TypeError:
            return _xt_apply_rotary_pos_emb(t, freqs)
    if freqs.ndim != 2:
        raise ValueError(f"freqs must be a 2D tensor of shape (seq_len, dim/2), got {tuple(freqs.shape)}")

    seq_len = t.shape[-2]
    if freqs.shape[0] != seq_len:
        raise ValueError(f"freqs seq_len mismatch: expected {seq_len}, got {freqs.shape[0]}")

    dim = t.shape[-1]
    rotary_dim = freqs.shape[-1] * 2
    if rotary_dim > dim:
        raise ValueError(f"rotary_dim={rotary_dim} cannot be greater than last dim={dim}")

    t_rot = t[..., :rotary_dim]
    t_pass = t[..., rotary_dim:]

    t_rot = t_rot.view(*t_rot.shape[:-1], freqs.shape[-1], 2)
    t1 = t_rot[..., 0]
    t2 = t_rot[..., 1]

    freqs = freqs.to(dtype=t.dtype, device=t.device)
    cos = freqs.cos()
    sin = freqs.sin()

    if isinstance(scale, th.Tensor):
        scale_t = scale.to(dtype=t.dtype, device=t.device)
    else:
        scale_t = th.tensor(scale, dtype=t.dtype, device=t.device)

    cos = cos * scale_t
    sin = sin * scale_t

    while cos.ndim < t1.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)

    out1 = t1 * cos - t2 * sin
    out2 = t1 * sin + t2 * cos
    out = th.stack([out1, out2], dim=-1).reshape(*t.shape[:-1], rotary_dim)

    if t_pass.numel() == 0:
        return out
    return th.cat([out, t_pass], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(th.ones(dim))
        self.native_rms_norm = float(th.__version__[:3]) >= 2.4

    def forward(self, x):
        if self.native_rms_norm:
            if self.weight.dtype in [th.float16, th.bfloat16]:
                x = x.to(self.weight.dtype)
            x = F.rms_norm(x, normalized_shape=(x.shape[-1],), weight=self.weight, eps=self.eps)
        else:
            variance = x.to(th.float32).pow(2).mean(-1, keepdim=True)
            x = x * th.rsqrt(variance + self.eps)
            if self.weight.dtype in [th.float16, th.bfloat16]:
                x = x.to(self.weight.dtype)
            x = x * self.weight
        return x


class RMSNorm1d(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(th.ones(dim))

    def forward(self, x: th.Tensor) -> th.Tensor:
        variance = x.to(th.float32).pow(2).mean(dim=1, keepdim=True)
        x = x * th.rsqrt(variance + self.eps)
        return x * self.weight.view(1, -1, 1)


class MLPBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        norm: Optional[str] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if norm is None:
            self.norm_layer = nn.Identity()
        elif norm == "BatchNorm":
            self.norm_layer = nn.BatchNorm1d(input_dim)
        elif norm == "RMSNorm":
            self.norm_layer = RMSNorm(input_dim)
        else:
            raise ValueError(f"Unsupported norm type: {norm}")

    def forward(self, x):
        x = self.norm_layer(x)
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_chn: int, out_chn: int):
        super().__init__()
        self.conv = nn.Conv1d(in_chn, out_chn, kernel_size=3, padding=1)
        self.gelu = nn.GELU()
        self.conv2 = nn.Conv1d(out_chn, out_chn, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: th.Tensor) -> th.Tensor:
        x = self.conv(x)
        x = self.gelu(x)
        x = self.conv2(x)
        x = self.dropout(x)
        return x


class AttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        qk_norm: Optional[str] = None,
    ):
        super().__init__()
        self.attn = Attention(
            processor=AttnProcessor(),
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            context_dim=None,
            context_pre_only=False,
            qk_norm=qk_norm,
        )
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: th.Tensor, mask: Optional[th.Tensor] = None, rope=None) -> th.Tensor:
        h = self.attn(x=x, mask=mask, rope=rope)
        h = self.proj(h)
        h = self.dropout(h)
        return x + h


class Attention(nn.Module):
    def __init__(
        self,
        processor: "JointAttnProcessor | AttnProcessor",
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        context_dim: Optional[int] = None,
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
    ):
        super().__init__()

        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Attention requires PyTorch 2.0 or newer.")

        self.processor = processor
        self.dim = dim
        self.heads = heads
        self.inner_dim = dim_head * heads
        self.dropout = dropout
        self.context_dim = context_dim
        self.context_pre_only = context_pre_only

        self.to_q = nn.Linear(dim, self.inner_dim)
        self.to_k = nn.Linear(dim, self.inner_dim)
        self.to_v = nn.Linear(dim, self.inner_dim)

        if qk_norm is None:
            self.q_norm = None
            self.k_norm = None
        elif qk_norm == "rms_norm":
            self.q_norm = RMSNorm(dim_head, eps=1e-6)
            self.k_norm = RMSNorm(dim_head, eps=1e-6)
        else:
            raise ValueError(f"Unimplemented qk_norm: {qk_norm}")

        if self.context_dim is not None:
            self.to_q_c = nn.Linear(context_dim, self.inner_dim)
            self.to_k_c = nn.Linear(context_dim, self.inner_dim)
            self.to_v_c = nn.Linear(context_dim, self.inner_dim)
            if qk_norm is None:
                self.c_q_norm = None
                self.c_k_norm = None
            elif qk_norm == "rms_norm":
                self.c_q_norm = RMSNorm(dim_head, eps=1e-6)
                self.c_k_norm = RMSNorm(dim_head, eps=1e-6)

        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim), nn.Dropout(dropout)])
        if self.context_dim is not None and not self.context_pre_only:
            self.to_out_c = nn.Linear(self.inner_dim, context_dim)

    def forward(
        self,
        x: th.Tensor,
        c: th.Tensor | None = None,
        mask: th.Tensor | None = None,
        rope=None,
        c_rope=None,
    ) -> th.Tensor:
        if c is not None:
            return self.processor(self, x, c=c, mask=mask, rope=rope, c_rope=c_rope)
        return self.processor(self, x, mask=mask, rope=rope)


class AttnProcessor:
    def __init__(self, pe_attn_head: int | None = None):
        self.pe_attn_head = pe_attn_head

    def __call__(self, attn: Attention, x: th.Tensor, mask: th.Tensor | None = None, rope=None) -> th.FloatTensor:
        batch_size = x.shape[0]

        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.q_norm is not None:
            query = attn.q_norm(query)
        if attn.k_norm is not None:
            key = attn.k_norm(key)

        if rope is not None:
            freqs, xpos_scale = rope
            q_xpos_scale, k_xpos_scale = (xpos_scale, xpos_scale**-1.0) if xpos_scale is not None else (1.0, 1.0)
            if self.pe_attn_head is not None:
                pn = self.pe_attn_head
                query[:, :pn, :, :] = apply_rotary_pos_emb(query[:, :pn, :, :], freqs, q_xpos_scale)
                key[:, :pn, :, :] = apply_rotary_pos_emb(key[:, :pn, :, :], freqs, k_xpos_scale)
            else:
                query = apply_rotary_pos_emb(query, freqs, q_xpos_scale)
                key = apply_rotary_pos_emb(key, freqs, k_xpos_scale)

        if mask is not None:
            attn_mask = None if mask.all().item() else mask.unsqueeze(1).unsqueeze(1)
        else:
            attn_mask = None

        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)
        x = attn.to_out[0](x)
        x = attn.to_out[1](x)

        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x


class JointAttnProcessor:
    def __call__(
        self,
        attn: Attention,
        x: th.Tensor,
        c: th.Tensor | None = None,
        mask: th.Tensor | None = None,
        rope=None,
        c_rope=None,
    ) -> th.FloatTensor:
        residual = x
        batch_size = c.shape[0]

        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)
        c_query = attn.to_q_c(c)
        c_key = attn.to_k_c(c)
        c_value = attn.to_v_c(c)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        c_query = c_query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        c_key = c_key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        c_value = c_value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.q_norm is not None:
            query = attn.q_norm(query)
        if attn.k_norm is not None:
            key = attn.k_norm(key)
        if attn.c_q_norm is not None:
            c_query = attn.c_q_norm(c_query)
        if attn.c_k_norm is not None:
            c_key = attn.c_k_norm(c_key)

        if rope is not None:
            freqs, xpos_scale = rope
            q_xpos_scale, k_xpos_scale = (xpos_scale, xpos_scale**-1.0) if xpos_scale is not None else (1.0, 1.0)
            query = apply_rotary_pos_emb(query, freqs, q_xpos_scale)
            key = apply_rotary_pos_emb(key, freqs, k_xpos_scale)
        if c_rope is not None:
            freqs, xpos_scale = c_rope
            q_xpos_scale, k_xpos_scale = (xpos_scale, xpos_scale**-1.0) if xpos_scale is not None else (1.0, 1.0)
            c_query = apply_rotary_pos_emb(c_query, freqs, q_xpos_scale)
            c_key = apply_rotary_pos_emb(c_key, freqs, k_xpos_scale)

        query = th.cat([query, c_query], dim=2)
        key = th.cat([key, c_key], dim=2)
        value = th.cat([value, c_value], dim=2)

        attn_mask = None
        if mask is not None:
            attn_mask = F.pad(mask, (0, c.shape[1]), value=True).unsqueeze(1).unsqueeze(1)
            attn_mask = attn_mask.expand(batch_size, attn.heads, query.shape[-2], key.shape[-2])

        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)
        x, c = x[:, : residual.shape[1]], x[:, residual.shape[1] :]

        x = attn.to_out[0](x)
        x = attn.to_out[1](x)
        if not attn.context_pre_only:
            c = attn.to_out_c(c)

        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x, c
