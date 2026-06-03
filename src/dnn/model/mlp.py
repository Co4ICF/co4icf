import torch as th
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional

from src.dnn.model.modules import (
    MLPBlock,
    Attention,
    AttentionBlock,
    ConvBlock,
    RMSNorm,
    RMSNorm1d,
)


class VanillaMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int],
        norm: Optional[str] = "BatchNorm",
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims
        self.norm = norm
        self.dropout = dropout

        self.blocks = nn.ModuleList()
        for i in range(len(hidden_dims)):
            if i == 0:
                block = MLPBlock(
                    self.input_dim, 
                    self.hidden_dims[i], 
                    self.hidden_dims[i],
                    self.norm,
                    self.dropout
                )
            else:
                block = MLPBlock(
                    self.hidden_dims[i-1], 
                    self.hidden_dims[i], 
                    self.hidden_dims[i],
                    self.norm,
                    self.dropout
                )
            self.blocks.append(block)

        self.fc_out = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.fc_out(x)
        return x

class ResMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        hidden_layers: int,
        norm: Optional[str] = "RMSNorm",
        dropout: float = 0.1
    ):

        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.norm = norm
        self.dropout = dropout


        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)

        self.blocks = nn.ModuleList()
        for i in range(self.hidden_layers):
            self.blocks.append(
                MLPBlock(
                    self.hidden_dim,
                    self.hidden_dim,
                    self.hidden_dim,
                    self.norm,
                    self.dropout
                )
            )
        
        self.fc2 = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(self, x):
        x = self.fc1(x)
        for block in self.blocks:
            x = x + block(x)
        x = self.fc2(x)
        return x

class ConvMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        conv_chns: int,
        conv_layers: int,
        norm: Optional[str] = "RMSNorm",
        dropout: float = 0.1,
        skip_conn: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.conv_chns = conv_chns
        self.conv_layers = conv_layers
        self.norm = norm
        self.dropout = dropout
        self.skip_conn = skip_conn

        if self.conv_layers < 1:
            raise ValueError("conv_layers must be >= 1")

        if self.norm is None:
            self.norm_layer = nn.Identity()
        elif self.norm == "BatchNorm":
            self.norm_layer = nn.BatchNorm1d(self.conv_chns)
        elif self.norm == "RMSNorm":
            self.norm_layer = RMSNorm1d(self.conv_chns)
        else:
            raise ValueError(f"Unsupported norm type: {self.norm}")

        self.in_proj = nn.Conv1d(1, self.conv_chns, kernel_size=7, padding=3)
        self.conv_blocks = nn.ModuleList(
            [ConvBlock(self.conv_chns, self.conv_chns) for _ in range(self.conv_layers)]
        )
        self.dropout_layer = nn.Dropout(dropout)

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Linear(self.conv_chns, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        if x.dim() != 2:
            raise ValueError(f"ConvMLP expects input of shape (B, input_dim), got {tuple(x.shape)}")
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {x.shape[1]}")

        h = x.unsqueeze(1)
        h = self.in_proj(h)

        for block in self.conv_blocks:
            h = self.norm_layer(h)
            h = h + block(h) if self.skip_conn else block(h)
            h = self.dropout_layer(h)

        h = self.pool(h).squeeze(-1)
        return self.head(h)


class AttentionMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        attn_layers: int,
        heads: int,
        dim_head: int,
        dropout: float,
        rope_time_tokens: int,
        rope_theta: float,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.attn_layers = attn_layers
        self.dim_head = dim_head
        self.rope_time_tokens = rope_time_tokens
        self.rope_theta = float(rope_theta)

        self.token_embed = nn.Linear(1, hidden_dim)

        self.layers = nn.ModuleList()
        for _ in range(attn_layers):
            self.layers.append(
                nn.ModuleList(
                    [
                        AttentionBlock(
                            dim=hidden_dim,
                            heads=heads,
                            dim_head=dim_head,
                            dropout=dropout,
                            qk_norm="rms_norm",
                        ),
                        MLPBlock(
                            input_dim=hidden_dim,
                            output_dim=hidden_dim,
                            hidden_dim=hidden_dim * 4,
                            norm="RMSNorm",
                            dropout=dropout,
                        ),
                    ]
                )
            )

        self.out_norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        if x.dim() != 2:
            raise ValueError(f"AttentionMLP expects input of shape (B, input_dim), got {tuple(x.shape)}")
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {x.shape[1]}")

        h = x.unsqueeze(-1)
        h = self.token_embed(h)

        if self.dim_head % 2 != 0:
            raise ValueError(f"dim_head must be even for RoPE, got dim_head={self.dim_head}")

        n = h.shape[1]
        time_n = min(self.rope_time_tokens, n)
        pos = th.zeros(n, device=h.device, dtype=th.float32)
        pos[:time_n] = th.arange(time_n, device=h.device, dtype=th.float32)

        half = self.dim_head // 2
        inv_freq = 1.0 / (
            self.rope_theta ** (th.arange(0, half, device=h.device, dtype=th.float32) / half)
        )
        freqs = pos[:, None] * inv_freq[None, :]
        rope = (freqs, None)

        for attn, ffn in self.layers:
            h = attn(h, mask=None, rope=rope)
            b, n, d = h.shape
            h2 = h.reshape(b * n, d)
            h2 = h2 + ffn(h2)
            h = h2.reshape(b, n, d)

        h = self.out_norm(h)
        pooled = h.mean(dim=1)
        return self.head(pooled)

if __name__ == "__main__":
    # simple debug / usage example for ConvMLP
    # text-shaped input: (batch, seq_len) of token embeddings projected to 1d signal

    batch_size = 42
    input_seq_len = 160 + 3
    output_seq_len = 160 * 5

    test_input = th.randn(batch_size, input_seq_len)

    # VanillaMLP
    vanillamlp = VanillaMLP(input_seq_len, output_seq_len, hidden_dims=[64, 86, 108])
    print(vanillamlp)
    test_output = vanillamlp(test_input)
    print(test_output.shape)

    resmlp = ResMLP(input_seq_len, output_seq_len, hidden_dim=64, hidden_layers=3)
    print(resmlp)
    test_output = resmlp(test_input)
    print(test_output.shape)