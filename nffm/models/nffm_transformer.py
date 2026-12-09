import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaLN(nn.Module):
    """
    Adaptive Layer Normalization conditioned on time embedding.
    Replaces standard LayerNorm with FiLM-style modulation:
        output = gamma(t) * LayerNorm(x) + beta(t)
    """
    def __init__(self, hidden_dim, time_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(time_dim, 2 * hidden_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, t_embed):
        """
        x:       [B, S, hidden_dim]
        t_embed: [B, time_dim]
        """
        x = self.norm(x)
        gamma, beta = self.proj(t_embed).unsqueeze(1).chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class AdaLNTransformerBlock(nn.Module):
    """
    Single transformer block with AdaLN time conditioning.

    Uses PyTorch's MultiheadAttention for the self-attention,
    and a SwiGLU FFN for the feed-forward sublayer.
    """
    def __init__(self, hidden_dim, num_heads, time_dim, expand_mul=2.67, dropout=0.0):
        super().__init__()
        expand_dim = int(hidden_dim * expand_mul)

        # AdaLN for attention sublayer
        self.adaln_attn = AdaLN(hidden_dim, time_dim)

        # PyTorch multi-head self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # AdaLN for FFN sublayer
        self.adaln_ffn = AdaLN(hidden_dim, time_dim)

        # SwiGLU FFN
        self.up_proj = nn.Linear(hidden_dim, 2 * expand_dim)
        self.down_proj = nn.Linear(expand_dim, hidden_dim)
        self.ffn_dropout = nn.Dropout(dropout)

        # Zero-init output projections for clean residual at init
        nn.init.zeros_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)

        # Zero-init the attention output projection
        nn.init.zeros_(self.self_attn.out_proj.weight)
        nn.init.zeros_(self.self_attn.out_proj.bias)

    def forward(self, x, t_embed):
        """
        x:       [B, S, hidden_dim]
        t_embed: [B, time_dim]
        """
        # Self-attention sublayer with pre-norm AdaLN
        y = self.adaln_attn(x, t_embed)
        y, _ = self.self_attn(y, y, y, need_weights=False)
        x = x + y

        # SwiGLU FFN sublayer with pre-norm AdaLN
        y = self.adaln_ffn(x, t_embed)
        gate_and_val = self.up_proj(y)
        gate, val = gate_and_val.chunk(2, dim=-1)
        y = F.silu(gate) * val
        y = self.ffn_dropout(y)
        y = self.down_proj(y)
        x = x + y

        return x


class NFFMTransformer(nn.Module):
    """
    Transformer-based velocity network for flow matching.

    Patchifies the flat input vector into a sequence of tokens,
    processes through AdaLN-conditioned transformer blocks,
    and unpatches back to the original dimension.

    Args:
        x_dim:       input/output vector dimension (e.g. 1024)
        patch_dim:   dimension of each token (x_dim must be divisible by patch_dim)
        hidden_dim:  transformer hidden dimension
        num_heads:   number of attention heads
        depth:       number of transformer blocks
        time_dim:    time embedding dimension
        num_freqs:   number of Fourier frequencies for time encoding
        expand_mul:  SwiGLU expansion multiplier
        dropout:     dropout rate
    """
    def __init__(
        self,
        x_dim: int = 1024,
        patch_dim: int = 64,
        hidden_dim: int = 512,
        num_heads: int = 8,
        depth: int = 8,
        time_dim: int = 256,
        num_freqs: int = 64,
        expand_mul: float = 2.67,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert x_dim % patch_dim == 0, "x_dim must be divisible by patch_dim"

        self.x_dim = x_dim
        self.patch_dim = patch_dim
        self.num_tokens = x_dim // patch_dim
        self.hidden_dim = hidden_dim

        # --- Fourier time embedding ---
        freqs = torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("freqs", (2.0 ** freqs) * math.pi)
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * num_freqs, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        # --- Patchify: project each patch into hidden_dim ---
        self.input_proj = nn.Linear(patch_dim, hidden_dim)

        # --- Learnable positional embedding for each token ---
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, hidden_dim) * 0.02)

        # --- Transformer blocks ---
        self.blocks = nn.ModuleList([
            AdaLNTransformerBlock(hidden_dim, num_heads, time_dim, expand_mul, dropout)
            for _ in range(depth)
        ])

        # --- Output: unpatchify back to x_dim ---
        self.output_norm = AdaLN(hidden_dim, time_dim)
        self.output_proj = nn.Linear(hidden_dim, patch_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _time_embed(self, t):
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        ang = t * self.freqs
        fourier = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.time_mlp(fourier)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x_t: [B, x_dim]
        t:   [B, 1] or [B]
        returns: velocity [B, x_dim]
        """
        B = x_t.shape[0]

        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.size(0) != B:
            t = t.expand(B, 1)

        # Time conditioning
        t_embed = self._time_embed(t)                          # [B, time_dim]

        # Patchify: [B, x_dim] -> [B, num_tokens, patch_dim] -> [B, num_tokens, hidden_dim]
        x = x_t.view(B, self.num_tokens, self.patch_dim)
        x = self.input_proj(x) + self.pos_embed

        # Transformer blocks
        for block in self.blocks:
            x = block(x, t_embed)

        # Unpatchify: [B, num_tokens, hidden_dim] -> [B, num_tokens, patch_dim] -> [B, x_dim]
        x = self.output_norm(x, t_embed)
        x = self.output_proj(x)
        x = x.reshape(B, self.x_dim)

        return x