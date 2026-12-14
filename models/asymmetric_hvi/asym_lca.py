"""Original channel cross-attention generalized to an explicit exchange width."""
import torch
from torch import nn
from einops import rearrange
from .asym_transformer_utils import LayerNorm, IEL


class AsymCAB(nn.Module):
    def __init__(self, x_dim, y_dim, exchange_dim, num_heads, bias=False):
        super().__init__()
        dims = (x_dim, y_dim, exchange_dim, num_heads)
        if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in dims):
            raise ValueError('Dimensions and heads must be positive integers')
        if exchange_dim % num_heads:
            raise ValueError('exchange_dim must be divisible by num_heads')
        self.x_dim, self.y_dim, self.exchange_dim = x_dim, y_dim, exchange_dim
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.q = nn.Conv2d(x_dim, exchange_dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(exchange_dim, exchange_dim, kernel_size=3,
                                stride=1, padding=1, groups=exchange_dim, bias=bias)
        self.kv = nn.Conv2d(y_dim, exchange_dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(exchange_dim * 2, exchange_dim * 2, kernel_size=3,
                                 stride=1, padding=1, groups=exchange_dim * 2, bias=bias)
        self.project_out = nn.Conv2d(exchange_dim, x_dim, kernel_size=1, bias=bias)

    def forward(self, x, y):
        # Operation order is deliberately identical to frozen Original CAB.
        b, c, h, w = x.shape
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = nn.functional.softmax(attn, dim=-1)
        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


class _AsymNormContract:
    @property
    def norm_x(self):
        return self.norm

    @property
    def norm_y(self):
        # No duplicate module registration, nor duplicate affine weights, in
        # equal-branch mode. Checkpoint names remain Original *.norm.weight/bias.
        return self.norm if self.source_norm is None else self.source_norm


class AsymHV_LCA(_AsymNormContract, nn.Module):
    def __init__(self, x_dim, y_dim, exchange_dim, heads, bias=False):
        super().__init__()
        self.gdfn = IEL(x_dim)
        self.norm = LayerNorm(x_dim)
        self.source_norm = None if x_dim == y_dim else LayerNorm(y_dim)
        self.ffn = AsymCAB(x_dim, y_dim, exchange_dim, heads, bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm_x(x), self.norm_y(y))
        x = self.gdfn(self.norm_x(x))
        return x


class AsymI_LCA(_AsymNormContract, nn.Module):
    def __init__(self, x_dim, y_dim, exchange_dim, heads, bias=False):
        super().__init__()
        self.norm = LayerNorm(x_dim)
        self.source_norm = None if x_dim == y_dim else LayerNorm(y_dim)
        self.gdfn = IEL(x_dim)
        self.ffn = AsymCAB(x_dim, y_dim, exchange_dim, heads, bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm_x(x), self.norm_y(y))
        x = x + self.gdfn(self.norm_x(x))
        return x
