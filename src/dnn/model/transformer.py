import torch
import torch.nn as nn
from x_transformers import Encoder, Decoder

class VannilaDecoder(nn.Module):
    """
    Continuous input decoder: for cond:(B, 3), x:(B, T, 1)
      cond: (B, 3)          -MLP->      cond: (B, 1, dim)
      cond + x              -concat->   xc: (B, 1 + T, dim)
      xc: (B, 1 + T, dim)   -Decoder->  y: (B, 1, output_dim)
    In this case, target parameters can be seen as the ``system prompt''.
    """
    def __init__(
        self,
        dim_in: int,                    # input dimension
        dim_out: int,                   # output dimension
        dim: int,                       # model dimension
        depth: int,                     # number of transformer blocks
        heads: int,                     # number of attention heads
        attn_dim_head: int,             # dimension per attention head
        max_seq_len: int,               # maximum sequence length
        ff_mult: int,                   # feedforward multiplier
        use_rmsnorm: bool,              # use RMSNorm instead of LayerNorm
        ff_glu: bool,                   # use gated linear unit in feedforward
        dropout: float,                 # dropout rate
    ):
        super().__init__()

        self.dim = dim
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.depth = depth
        self.heads = heads
        self.attn_dim_head = attn_dim_head
        self.max_seq_len = max_seq_len
        self.ff_mult = ff_mult
        self.use_rmsnorm = use_rmsnorm
        self.ff_glu = ff_glu
        self.dropout = dropout

        # project input features to model dim
        self.in_proj = nn.Linear(dim_in, dim)

        # project condition to ONE token in model dim
        self.cond_proj = nn.Sequential(
            nn.Linear(3, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        # attention block: attention('a') + ffn('f')
        custom_layers = tuple(['a', 'f'] * depth)
        self.attn_layers = Decoder(
            dim=dim,
            heads=heads,
            attn_dim_head=attn_dim_head,
            rotary_pos_emb=True,
            use_rmsnorm=use_rmsnorm,
            ff_glu=ff_glu,
            ff_mult=ff_mult,
            attn_dropout=dropout,
            ff_dropout=dropout,
            custom_layers=custom_layers,
        )

        self.out_proj = nn.Linear(dim, self.dim_out)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor | None = None):
        """
        x: (B, T, 1)
        cond: (B, 3)
        mask: (B, T) bool, True 表示有效 token（和 x-transformers 示例一致）
        """

        assert x.dim() == 3, "x must be [B,T,C]"
        B, T, C = x.shape
        assert C == self.dim_in
        assert cond.shape == (B, 3)

        # type check
        if x.dim() != 3 or x.shape[-1] != self.dim_in:
            raise ValueError(f"x must be (B, T, {self.dim_in}), got {tuple(x.shape)}")
        if cond.dim() != 2 or cond.shape[-1] != 3:
            raise ValueError(f"cond must be (B, 3), got {tuple(cond.shape)}")

        hx = self.in_proj(x)            # (B, T, dim)
        hc = self.cond_proj(cond)       # (B, 1, dim)
        h = torch.cat([hc, hx], dim=1)  # (B, 1+T, dim)

        h = self.attn_layers(h, mask=mask)  # (B, 1+T, dim)

        if mask is None:
            last = h[:, -1, :]  # (B, dim)
        else:
            if mask.dim() != 2 or mask.shape[:2] != h.shape[:2]:
                raise ValueError(
                    f"mask must be (B, T) matching x, got {tuple(mask.shape)} for x={tuple(x.shape)}"
                )
            last_idx = mask.long().sum(dim=1).clamp(min=1) - 1  # (B,)
            last = h.gather(1, last_idx.view(-1, 1, 1).expand(-1, 1, h.size(-1))).squeeze(1)

        y = self.out_proj(last).unsqueeze(1)  # (B, 1, dim_out)
        return y


class DiT1D(nn.Module):
    """
    1D 'DiT-like' skeleton using x-transformers:
    - condition [B, 3] -> one prepend token
    - input sequence [B, L, 1 or 5]
    - causal decoder with RoPE
    - output next-step-style [B, 1, 4] by taking last position
    """
    def __init__(
        self,
        dim_in: int,                    # input dimension
        dim_out: int,                   # output dimension
        dim: int,                       # model dimension
        depth: int,                     # number of transformer blocks
        heads: int,                     # number of attention heads
        attn_dim_head: int,             # dimension per attention head
        max_seq_len: int,               # maximum sequence length
        ff_mult: int,                   # feedforward multiplier
        use_rmsnorm: bool,              # use RMSNorm instead of LayerNorm
        ff_glu: bool,                   # use gated linear unit in feedforward
        dropout: float,                 # dropout rate
    ):
        super().__init__()

        custom_layers = tuple(['a', 'f'] * depth)
        attn_layers = Decoder(
            dim=dim,
            heads=heads,
            attn_dim_head=attn_dim_head,
            rotary_pos_emb=True,
            use_rmsnorm=use_rmsnorm,
            ff_glu=ff_glu,
            ff_mult=ff_mult,
            attn_dropout=dropout,
            ff_dropout=dropout,
            custom_layers=custom_layers,
        )

        self.out_proj = nn.Linear(dim, dim_out)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor | None = None):
        """
        x:    [B, L, dim_in]
        cond: [B, 3]
        mask: [B, L]  (True for valid tokens), optional
        returns: [B, 1, dim_out]
        """
        B, L, _ = x.shape

        h = self.in_proj(x)                      # [B, L, dim]
        c = self.cond_proj(cond).unsqueeze(1)    # [B, 1, dim]

        h = torch.cat([c, h], dim=1)             # [B, 1+L, dim]

        if mask is not None:
            cond_mask = torch.ones(B, 1, device=mask.device, dtype=mask.dtype)
            mask = torch.cat([cond_mask, mask], dim=1)  # [B, 1+L]

        h = self.tr(h, mask=mask)                # [B, 1+L, dim]
        h = h + self.repr_mlp(h)                 # representation MLP (whole-stack)

        y_last = self.out_proj(h[:, -1:, :])     # [B, 1, 4]
        return y_last

# quick test
if __name__ == "__main__":
    B, T, dim, dim_out = 4, 32, 256, 4
    model = VannilaDecoder(
        dim=dim,
        depth=6,
        heads=4,
        attn_dim_head=64,
        max_seq_len=64,
        ff_mult=4,
        use_rmsnorm=True,
        ff_glu=True,
        dropout=0.1,
        dim_out=dim_out,
    )
    x = torch.randn(B, T, 1)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, -5:] = False  # mask out last 5 tokens for some samples
    
    y = model(x, mask=mask)
    assert y.shape == (B, 1, dim_out), f"Expected (B, 1, {dim_out}), got {y.shape}"
    
    y_no_mask = model(x)
    assert y_no_mask.shape == (B, 1, dim_out), f"Expected (B, 1, {dim_out}), got {y_no_mask.shape}"
    
    param_count = 0
    for param in model.parameters():
        param_count += param.numel()
    print(f"Total parameters: {param_count}")
    print("VannilaDecoder test passed!")
