from __future__ import annotations

import torch
import torch.nn as nn


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)


class ARTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        y_dim: int,
        max_len: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.y_dim = int(y_dim)
        self.max_len = int(max_len)
        self.d_model = int(d_model)

        self.ctx_proj = nn.Linear(self.input_dim, self.d_model)
        self.y_embed = nn.Linear(self.y_dim, self.d_model)

        self.pos_emb = nn.Parameter(torch.randn(self.max_len, self.d_model) * 0.02)
        self.start_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation=str(activation),
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(num_layers))

        self.out_norm = nn.LayerNorm(self.d_model)
        self.y_head = nn.Linear(self.d_model, self.y_dim)
        self.stop_head = nn.Linear(self.d_model, 1)

    def forward(
        self,
        context: torch.Tensor,
        y_in: torch.Tensor,
        y_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if context.dim() != 2:
            raise ValueError(f"context must be (B, input_dim), got {tuple(context.shape)}")
        if y_in.dim() != 3:
            raise ValueError(f"y_in must be (B, T, y_dim), got {tuple(y_in.shape)}")

        b, t, dy = y_in.shape
        if dy != self.y_dim:
            raise ValueError(f"Expected y_dim={self.y_dim}, got {dy}")
        if t > self.max_len:
            raise ValueError(f"Sequence length {t} exceeds max_len={self.max_len}")

        ctx = self.ctx_proj(context).unsqueeze(1)
        tok = self.y_embed(y_in) + ctx

        tok = tok + self.pos_emb[:t, :].unsqueeze(0)
        if t > 0:
            tok[:, :1, :] = tok[:, :1, :] + self.start_token.expand(b, 1, self.d_model)

        attn_mask = _causal_mask(t, device=tok.device)
        key_padding_mask = None
        if y_mask is not None:
            if y_mask.shape != (b, t):
                raise ValueError(f"y_mask must be (B, T) matching y_in, got {tuple(y_mask.shape)}")
            key_padding_mask = ~y_mask.bool()

        h = self.encoder(tok, mask=attn_mask, src_key_padding_mask=key_padding_mask)
        h = self.out_norm(h)

        y_pred = self.y_head(h)
        stop_logits = self.stop_head(h).squeeze(-1)
        return y_pred, stop_logits

    @torch.no_grad()
    def generate(
        self,
        context: torch.Tensor,
        max_len: int | None = None,
        stop_threshold: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        self.eval()

        if context.dim() != 2:
            raise ValueError(f"context must be (B, input_dim), got {tuple(context.shape)}")

        b = int(context.shape[0])
        gen_len = int(self.max_len if max_len is None else max_len)
        gen_len = max(1, gen_len)
        win = int(self.max_len)

        y_out = torch.zeros((b, gen_len, self.y_dim), device=context.device, dtype=torch.float32)
        stop_logits_out = torch.zeros((b, gen_len), device=context.device, dtype=torch.float32)

        finished = torch.zeros((b,), device=context.device, dtype=torch.bool)
        stop_idx = torch.full((b,), gen_len - 1, device=context.device, dtype=torch.long)

        for t in range(gen_len):
            seq_len = min(t + 1, win)
            start = max(0, t + 1 - win)

            y_in = torch.zeros((b, seq_len, self.y_dim), device=context.device, dtype=torch.float32)
            if seq_len > 1:
                y_in[:, 1:, :] = y_out[:, start : start + seq_len - 1, :]

            y_pred, stop_logits = self.forward(context=context, y_in=y_in, y_mask=None)
            y_t = y_pred[:, seq_len - 1, :]
            s_t = stop_logits[:, seq_len - 1]

            y_out[:, t, :] = y_t
            stop_logits_out[:, t] = s_t

            p = torch.sigmoid(s_t)
            newly_finished = (~finished) & (p > float(stop_threshold))
            if newly_finished.any():
                stop_idx = torch.where(newly_finished, torch.full_like(stop_idx, t), stop_idx)
                finished = finished | newly_finished
            if finished.all():
                break

        return {
            "y": y_out,
            "stop_logits": stop_logits_out,
            "stop_idx": stop_idx,
        }
