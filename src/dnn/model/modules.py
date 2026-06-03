from __future__ import annotations

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional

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
    """
    Pre-Norm MLP Block: Norm -> FC -> activation -> Dropout -> FC -> Dropout
    """
    def __init__(
        self, 
        input_dim: int, 
        output_dim: int, 
        hidden_dim: int, 
        norm: Optional[str] = None,     # "BatchNorm" | "RMSNorm" | None
        dropout: float = 0.0,
    ):
        super().__init__()

        self.input_dim:int = input_dim
        self.output_dim:int = output_dim
        self.hidden_dim:int = hidden_dim
        self.norm:Optional[str] = norm
        self.dropout:float = dropout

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
        """
        x: (batch_size, input_dim)
        """
        x = self.norm_layer(x)
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.dropout2(x)
        return x

class ConvBlock(nn.Module):
    def __init__(
        self,
        in_chn: int,
        out_chn: int,
    ):
        super().__init__()
        self.conv = nn.Conv1d(in_chn, out_chn, kernel_size=3, padding=1)
        self.gelu = nn.GELU()
        self.conv2 = nn.Conv1d(out_chn, out_chn, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        x: (batch_size, in_chn, length)
        """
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
        processor: JointAttnProcessor | AttnProcessor,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        context_dim: Optional[int] = None,  # if not None -> joint attention
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
    ):
        super().__init__()

        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Attention equires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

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

        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(self.inner_dim, dim))
        self.to_out.append(nn.Dropout(dropout))

        if self.context_dim is not None and not self.context_pre_only:
            self.to_out_c = nn.Linear(self.inner_dim, context_dim)

    def forward(
        self,
        x: float["b n d"],  # noised input x  # noqa: F722
        c: float["b n d"] = None,  # context c  # noqa: F722
        mask: bool["b n"] | None = None,  # noqa: F722
        rope=None,  # rotary position embedding for x
        c_rope=None,  # rotary position embedding for c
    ) -> th.Tensor:
        if c is not None:
            return self.processor(self, x, c=c, mask=mask, rope=rope, c_rope=c_rope)
        else:
            return self.processor(self, x, mask=mask, rope=rope)


class AttnProcessor:
    def __init__(
        self,
        pe_attn_head: int | None = None,  # number of attention head to apply rope, None for all
    ):
        self.pe_attn_head = pe_attn_head

    def __call__(
        self,
        attn: Attention,
        x: float["b n d"],  # noised input x  # noqa: F722
        mask: bool["b n"] | None = None,  # noqa: F722
        rope=None,  # rotary position embedding
    ) -> th.FloatTensor:
        batch_size = x.shape[0]

        # `sample` projections
        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)

        # attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # qk norm
        if attn.q_norm is not None:
            query = attn.q_norm(query)
        if attn.k_norm is not None:
            key = attn.k_norm(key)

        # apply rotary position embedding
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

        # mask. e.g. inference got a batch with different target durations, mask out the padding
        if mask is not None:
            if mask.all().item():
                attn_mask = None
            else:
                attn_mask = mask
                #WARNING: This is extremely slow.
                attn_mask = attn_mask.unsqueeze(1).unsqueeze(1)  # 'b n -> b 1 1 n'
                # attn_mask = attn_mask.expand(batch_size, attn.heads, query.shape[-2], key.shape[-2])
        else:
            attn_mask = None

        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)

        # linear proj
        x = attn.to_out[0](x)
        # dropout
        x = attn.to_out[1](x)

        if mask is not None:
            mask = mask.unsqueeze(-1)
            x = x.masked_fill(~mask, 0.0)

        return x


# Joint Attention processor for MM-DiT
# modified from diffusers/src/diffusers/models/attention_processor.py


class JointAttnProcessor:
    def __init__(self):
        pass

    def __call__(
        self,
        attn: Attention,
        x: float["b n d"],  # noised input x  # noqa: F722
        c: float["b nt d"] = None,  # context c, here text # noqa: F722
        mask: bool["b n"] | None = None,  # noqa: F722
        rope=None,  # rotary position embedding for x
        c_rope=None,  # rotary position embedding for c
    ) -> th.FloatTensor:
        residual = x

        batch_size = c.shape[0]

        # `sample` projections
        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)

        # `context` projections
        c_query = attn.to_q_c(c)
        c_key = attn.to_k_c(c)
        c_value = attn.to_v_c(c)

        # attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        c_query = c_query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        c_key = c_key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        c_value = c_value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # qk norm
        if attn.q_norm is not None:
            query = attn.q_norm(query)
        if attn.k_norm is not None:
            key = attn.k_norm(key)
        if attn.c_q_norm is not None:
            c_query = attn.c_q_norm(c_query)
        if attn.c_k_norm is not None:
            c_key = attn.c_k_norm(c_key)

        # apply rope for context and noised input independently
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

        # joint attention
        query = th.cat([query, c_query], dim=2)
        key = th.cat([key, c_key], dim=2)
        value = th.cat([value, c_value], dim=2)

        # mask. e.g. inference got a batch with different target durations, mask out the padding
        if mask is not None:
            attn_mask = F.pad(mask, (0, c.shape[1]), value=True)  # no mask for c (text)
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(1)  # 'b n -> b 1 1 n'
            attn_mask = attn_mask.expand(batch_size, attn.heads, query.shape[-2], key.shape[-2])
        else:
            attn_mask = None

        x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        x = x.to(query.dtype)

        # Split the attention outputs.
        x, c = (
            x[:, : residual.shape[1]],
            x[:, residual.shape[1] :],
        )

        # linear proj
        x = attn.to_out[0](x)
        # dropout
        x = attn.to_out[1](x)
        if not attn.context_pre_only:
            c = attn.to_out_c(c)

        if mask is not None:
            mask = mask.unsqueeze(-1)
            x = x.masked_fill(~mask, 0.0)
            # c = c.masked_fill(~mask, 0.)  # no mask for c (text)

        return x, c


if __name__ == "__main__":
    import torch
    from src.dnn.model.modules import Attention, MLPBlock
    from src.dnn.model.modules import JointAttnProcessor, AttnProcessor

    # 配置一些简单的超参数
    batch_size = 2
    seq_len = 16
    ctx_len = 10
    dim = 64
    heads = 4
    dim_head = 16

    # 测试 MLPBlock
    print("==== 测试 MLPBlock ====")
    mlp = MLPBlock(input_dim=dim, output_dim=dim, hidden_dim=dim, batch_norm=True, dropout=0.1)
    x = torch.randn(batch_size, dim)
    y = mlp(x)
    print(f"输入形状: {x.shape}, 输出形状: {y.shape}")

    # 测试普通 Attention（自注意力）
    print("\n==== 测试普通 Attention (AttnProcessor) ====")
    attn_proc = AttnProcessor()
    attn = Attention(
        processor=attn_proc,
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        dropout=0.0,
        context_dim=None,
        context_pre_only=False,
        qk_norm=None,
    )
    x_seq = torch.randn(batch_size, seq_len, dim)
    out = attn(x_seq)
    print(f"自注意力输入形状: {x_seq.shape}, 输出形状: {out.shape}")

    # 测试联合 Attention（带 context）
    print("\n==== 测试联合 Attention (JointAttnProcessor) ====")
    joint_proc = JointAttnProcessor()
    joint_attn = Attention(
        processor=joint_proc,
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        dropout=0.0,
        context_dim=dim,
        context_pre_only=False,
        qk_norm=None,
    )

    x = torch.randn(batch_size, seq_len, dim)      # target 序列
    c = torch.randn(batch_size, ctx_len, dim)      # context 序列
    # mask: True 保留，False 为 padding
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mask[0, -2:] = False  # 模拟第一个样本后两个为 padding

    x_out, c_out = joint_proc(
        joint_attn,
        hidden_states=x,
        residual=x,
        encoder_hidden_states=c,
        attention_mask=mask,
    )
    print(f"联合注意力 x_out 形状: {x_out.shape}, c_out 形状: {c_out.shape}")