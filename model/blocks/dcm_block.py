# model/blocks/dcm_block.py
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .csim import CSIMFusion  

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    try:
        from selective_scan import selective_scan_fn  # type: ignore
    except Exception:
        selective_scan_fn = None


# -------------------------
# Utils
# -------------------------
try:
    from timm.models.layers import DropPath
except Exception:
    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.dim() - 1)
            rand = x.new_empty(shape).bernoulli_(keep_prob)
            return x * rand / keep_prob


class LayerNorm2d(nn.Module):
    """
    LN over channel dimension for each spatial location (NCHW).
    统计用 fp32，输出回输入 dtype，避免 AMP 下整支变 fp32 + fp16 数值不稳。
    """
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"LayerNorm2d expects 4D [B,C,H,W], got {tuple(x.shape)}")

        dtype = x.dtype
        x_f = x.float()
        mean = x_f.mean(dim=1, keepdim=True)
        var = (x_f - mean).pow(2).mean(dim=1, keepdim=True)
        x_n = (x_f - mean) / torch.sqrt(var + self.eps)
        x_n = x_n.to(dtype)

        w = self.weight.to(dtype)
        b = self.bias.to(dtype)
        return x_n * w + b


def _build_col_index(H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    raster 展平 idx = h*W + w
    column-major 顺序：
      for w in 0..W-1:
        for h in 0..H-1:
          idx = h*W + w
    返回:
      idx_col:  raster -> col-major 的索引
      inv_idx_col: col-major -> raster 的逆索引
    """
    h = torch.arange(H, device=device)               # [H]
    w = torch.arange(W, device=device)               # [W]
    h_rep = h.repeat(W)                              # [W*H]
    w_rep = w.repeat_interleave(H)                   # [W*H]
    idx_col = h_rep * W + w_rep                      # [L]
    L = H * W
    inv_idx_col = torch.empty(L, dtype=torch.long, device=device)
    inv_idx_col[idx_col] = torch.arange(L, device=device)
    return idx_col, inv_idx_col


# -------------------------
# NCHW SS2D (no permute)
# -------------------------
class SS2D_NCHW(nn.Module):
    """
    NCHW 原生 SS2D，避免 NHWC 与 permute。
    selective_scan 核心段强制 fp32，输出 cast 回输入 dtype，保证 AMP 可用。
    输入输出: [B, C, H, W] (C = d_model)
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: int = 2,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        dropout: float = 0.0,
        conv_bias: bool = True,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # 用 1x1 Conv 替代 NHWC Linear
        self.in_proj = nn.Conv2d(d_model, 2 * self.d_inner, kernel_size=1, bias=bias)

        # depthwise conv
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            bias=conv_bias,
        )
        self.act = nn.SiLU(inplace=True)

        # 方向数 K=4
        self.K = 4
        out_dim = self.dt_rank + 2 * self.d_state

        # x_proj_weight: [K, out_dim, d_inner]
        self.x_proj_weight = nn.Parameter(torch.empty(self.K, out_dim, self.d_inner))
        nn.init.kaiming_uniform_(self.x_proj_weight, a=math.sqrt(5))

        # dt_projs_weight: [K, d_inner, dt_rank], dt_projs_bias: [K, d_inner]
        self.dt_projs_weight = nn.Parameter(torch.empty(self.K, self.d_inner, self.dt_rank))
        self.dt_projs_bias = nn.Parameter(torch.empty(self.K, self.d_inner))
        self._init_dt(dt_scale, dt_init, dt_min, dt_max, dt_init_floor)

        # A_logs: [K*d_inner, d_state], Ds: [K*d_inner]
        self.A_logs = self._A_log_init(self.d_state, self.d_inner, copies=self.K, merge=True)
        self.Ds = self._D_init(self.d_inner, copies=self.K, merge=True)

        # out norm & out proj
        self.out_norm = LayerNorm2d(self.d_inner, eps=1e-6)
        self.out_proj = nn.Conv2d(self.d_inner, d_model, kernel_size=1, bias=bias)

        # cache: {(H,W,device_type,device_index) : (idx_col, inv_idx_col)}
        self._index_cache = {}

    def _init_dt(self, dt_scale, dt_init, dt_min, dt_max, dt_init_floor):
        dt_init_std = (self.dt_rank ** -0.5) * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_projs_weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_projs_weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(self.K, self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_projs_bias.copy_(inv_dt)

    @staticmethod
    def _A_log_init(d_state, d_inner, copies=4, merge=True):
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(d_inner, 1)
        A_log = torch.log(A)
        if copies > 1:
            A_log = A_log.unsqueeze(0).repeat(copies, 1, 1)  # [K, d_inner, d_state]
            if merge:
                A_log = A_log.reshape(copies * d_inner, d_state)
        return nn.Parameter(A_log)

    @staticmethod
    def _D_init(d_inner, copies=4, merge=True):
        D = torch.ones(d_inner, dtype=torch.float32)
        if copies > 1:
            D = D.unsqueeze(0).repeat(copies, 1)  # [K, d_inner]
            if merge:
                D = D.reshape(copies * d_inner)
        return nn.Parameter(D)

    def _get_col_index(self, H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (H, W, device.type, device.index if device.type == "cuda" else -1)
        cached = self._index_cache.get(key, None)
        if cached is not None:
            return cached
        idx_col, inv_idx_col = _build_col_index(H, W, device=device)
        self._index_cache[key] = (idx_col, inv_idx_col)
        return idx_col, inv_idx_col

    def forward_core(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, d_inner, H, W]
        return: [B, d_inner, H, W]  (dtype 跟 x 保持一致)
        """
        if selective_scan_fn is None:
            return x

        dtype_in = x.dtype
        B, D, H, W = x.shape
        L = H * W
        device = x.device

        # selective_scan 核心段强制 fp32，结束后 cast 回 dtype_in，避免 AMP 失效
        with torch.cuda.amp.autocast(enabled=False):
            x32 = x.float()

            x_raster = x32.reshape(B, D, L)  # [B,D,L]
            idx_col, inv_idx_col = self._get_col_index(H, W, device)

            x_col = x_raster.index_select(dim=2, index=idx_col)  # [B,D,L] col-major
            x_raster_rev = torch.flip(x_raster, dims=[-1])
            x_col_rev = torch.flip(x_col, dims=[-1])

            # [B,K,D,L]
            xs = torch.stack([x_raster, x_col, x_raster_rev, x_col_rev], dim=1)

            # [B,K,out_dim,L]
            x_dbl = torch.einsum("bkdl,kod->bkol", xs, self.x_proj_weight.float())
            dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

            # dts -> [B,K,D,L]
            dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight.float())
            dts = dts + self.dt_projs_bias.float().view(1, self.K, D, 1)

            # reshape for scan
            xs2 = xs.reshape(B, self.K * D, L)                     # [B,KD,L]
            dts2 = dts.contiguous().reshape(B, self.K * D, L)      # [B,KD,L]

            Bs = Bs.reshape(B, self.K, self.d_state, L)
            Cs = Cs.reshape(B, self.K, self.d_state, L)

            Ds = self.Ds.float().view(-1)                          # [KD]
            As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # [KD,d_state]

            out = selective_scan_fn(
                xs2, dts2,
                As, Bs, Cs, Ds,
                z=None,
                delta_bias=None,           # 已经加到 dts 里了
                delta_softplus=True,
                return_last_state=False,
            )  # [B,KD,L]

            out_y = out.reshape(B, self.K, D, L)  # [B,K,D,L]

            y_row = out_y[:, 0]                           # raster
            y_col = out_y[:, 1]                           # col-major
            y_row_rev = torch.flip(out_y[:, 2], dims=[-1])
            y_col_rev = torch.flip(out_y[:, 3], dims=[-1])

            # col-major -> raster
            y_col_raster = y_col.index_select(dim=2, index=inv_idx_col)
            y_col_rev_raster = y_col_rev.index_select(dim=2, index=inv_idx_col)

            y = (y_row + y_row_rev + y_col_raster + y_col_rev_raster).reshape(B, D, H, W)

        return y.to(dtype_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]  (C=d_model)
        """
        xz = self.in_proj(x)                         # [B,2*d_inner,H,W]
        x_part, z_part = torch.chunk(xz, 2, dim=1)    # [B,d_inner,H,W] each

        x_part = self.act(self.conv2d(x_part))        # [B,d_inner,H,W]
        y = self.forward_core(x_part)                 # [B,d_inner,H,W]

        y = self.out_norm(y)
        y = y * F.silu(z_part)                        # gating (dtype 保持一致)
        y = self.out_proj(y)                          # [B,d_model,H,W]

        if self.dropout is not None:
            y = self.dropout(y)
        return y


class VSSBlockNCHW(nn.Module):
    """
    NCHW 原生 VSSBlock：
      x + DropPath( SS2D_NCHW( LN2d(x) ) )
    """
    def __init__(
        self,
        hidden_dim: int,
        drop_path: float = 0.0,
        d_state: int = 16,
        attn_drop_rate: float = 0.0,
    ):
        super().__init__()
        self.ln_1 = LayerNorm2d(hidden_dim, eps=1e-6)
        self.self_attention = SS2D_NCHW(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop_path(self.self_attention(self.ln_1(x)))


# -------------------------
# CNN branch
# -------------------------
class CNNResBlock(nn.Module):
    """
    Conv3x3 -> BN -> SiLU -> Conv3x3 -> BN -> +Fin -> SiLU
    """
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + identity)
        return out


# -------------------------
# DCM Block
# -------------------------
class DCMBlock(nn.Module):
    
    def __init__(
        self,
        channels: int,
        csim_reduction: int = 16,
        drop_path: float = 0.0,
        d_state: int = 16,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.cnn_branch = CNNResBlock(channels)
        self.mamba_branch = VSSBlockNCHW(
            hidden_dim=channels,
            drop_path=drop_path,
            d_state=d_state,
            attn_drop_rate=attn_drop,
        )
        self.csim_fusion = CSIMFusion(channels=channels, reduction=csim_reduction)

    def forward(self, F_in: torch.Tensor, return_weight: bool = False):
        F_cnn = self.cnn_branch(F_in)     # [B,C,H,W]
        F_ssm = self.mamba_branch(F_in)   # [B,C,H,W]

        X_ref = F_cnn + F_ssm
        F_fused, W = self.csim_fusion(F_cnn, F_ssm)  # W: [B,C,H,W]

        F_out = F_fused

        if return_weight:
            return F_out, W, X_ref, F_cnn, F_ssm
        return F_out


if __name__ == "__main__":
    B, C, H, W = 2, 96, 64, 64
    x = torch.randn(B, C, H, W)

    blk = DCMBlock(channels=C, csim_reduction=16, drop_path=0.0, d_state=16, attn_drop=0.0)
    y, w, *_ = blk(x, return_weight=True)
    print("out:", y.shape, "w:", w.shape)
