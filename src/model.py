import math
from typing import Any
import torch
import torch.nn as nn

from LoT_Implementation.src.config import Config
from LoT_Implementation.src.layout import Layout
from LoT_Implementation.src.tokens import ExtentHeads, ExtentTokenizer, sincos_pos_embed_2d

class TimestepEmbedder(nn.Module):
    def __init__(self, width, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, width), nn.SiLU(), nn.Linear(width, width))

    @staticmethod
    def sinusoidal(t, dim, max_period=10000.0):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        return self.mlp(self.sinusoidal(t * 10000.0, self.freq_dim))

class DiTBlock(nn.Module):
    def __init__(self, width, heads, mlp_ratio) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.adaLN[1].weight) # type: ignore
        nn.init.zeros_(self.adaLN[1].bias) # type: ignore

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(c).chunk(6, dim=-1)
        h = self.norm1(x) # normalize
        h = h * (1 + scale1[:, None]) + shift1[:, None] # modulate
        h, _ = self.attn(h, h, h) # attention
        x = x + gate1[:, None] * h # add back to x

        g = self.norm2(x)
        g = g * (1 + scale2[:, None]) + shift2[:, None]
        g = self.mlp(g)
        x = x + gate2[:, None] * g

        return x

class BaselineDiT(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.patch, self.grid = cfg.patch, cfg.grid

        self.embed = nn.Linear(cfg.patch_dim((1, 1)), cfg.width)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.y_embed = nn.Embedding(cfg.num_classes, cfg.width)
        self.blocks = nn.ModuleList(
            [DiTBlock(cfg.width, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth)]
        )
        self.layer1 = nn.LayerNorm(cfg.width, elementwise_affine=False)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.layer2 = nn.Linear(cfg.width, cfg.patch_dim((1, 1)))

        rows, cols = torch.meshgrid(torch.arange(cfg.grid), torch.arange(cfg.grid), indexing="ij")
        coords = torch.stack([rows, cols], dim=-1).reshape(-1, 2).float()
        self.register_buffer("pos", sincos_pos_embed_2d(coords, cfg.width)) 

    def forward(self, x_t, t, y):
        B, C, H, W = x_t.shape
        p, g = self.patch, self.grid

        # patchify
        x = x_t.reshape(B, C, g, p, g, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(B, g*g, C*p*p)

        # embed + positions
        tokens = self.embed(x) + self.pos

        # conditioning + blocks
        c = self.t_embed(t) + self.y_embed(y)
        for block in self.blocks:
            tokens = block(tokens, c)

        # last layer
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        out = self.layer1(tokens) * (1 + scale[:, None]) + shift[:, None]
        out = self.layer2(out)

        out = out.reshape(B, g, g, C, p, p)
        out = out.permute(0, 3, 1, 4, 2, 5)
        out = out.reshape(B, C, H, W)

        return out

class LotDiT(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = ExtentTokenizer(cfg)
        self.t_embed = TimestepEmbedder(cfg.width)
        self.y_embed = nn.Embedding(cfg.num_classes, cfg.width)
        self.blocks = nn.ModuleList(
            [DiTBlock(cfg.width, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth)]
        )
        self.heads = ExtentHeads(cfg)

    def forward(self, x_t, t, y, layout):
        tokens, order = self.tokenizer(x_t, layout)
        c = self.t_embed(t) + self.y_embed(y)
        for block in self.blocks:
            tokens = block(tokens, c)
        return self.heads(tokens, c, layout, order, x_t.shape)
