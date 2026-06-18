# model/blocks/dcm_block.py
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from .csim import CSIMFusion  # 仍然复用你 csim.py 里的 CSIMFusion

# selective_scan 尽量复用你环境里已有实现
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
    与 NHWC 的 nn.LayerNorm(C) 在语义上对齐：对每个 (h,w) 做通道归一化。
    """
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W]
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


def _build_col_index(H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    给定 raster 展平顺序 idx = h*W + w
    构造 column-major 顺序的索引 idx_col，使序列按列遍历：
      for w in 0..W-1:
        for h in 0..H-1:
          idx = h*W + w

    同时构造 inv_idx_col，使得：
      x_col = x_raster[:, :, idx_col]
      x_raster = x_col[:, :, inv_idx_col]
    """
    h = torch.arange(H, device=device)          # [H]
    w = torch.arange(W, device=device)          # [W]
    h_rep = h.repeat(W)                         # [W*H] 0..H-1 repeated W times
    w_rep = w.repeat_interleave(H)              # [W*H] each w repeated H times
    idx_col = h_rep * W + w_rep                 # [L]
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
    仍然调用 selective_scan_fn 做 SSM 核心，方向扫描用 index gather/scatter 完成。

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

        # dt_projs_weight: [K, d_inner, dt_rank]
        self.dt_projs_weight = nn.Parameter(torch.empty(self.K, self.d_inner, self.dt_rank))
        # dt_projs_bias: [K, d_inner]
        self.dt_projs_bias = nn.Parameter(torch.empty(self.K, self.d_inner))
        self._init_dt(dt_scale, dt_init, dt_min, dt_max, dt_init_floor)

        # A_logs: [K*d_inner, d_state], Ds: [K*d_inner]
        self.A_logs = self._A_log_init(self.d_state, self.d_inner, copies=self.K, merge=True)
        self.Ds = self._D_init(self.d_inner, copies=self.K, merge=True)

        # out norm 和 out proj
        self.out_norm = LayerNorm2d(self.d_inner, eps=1e-6)
        self.out_proj = nn.Conv2d(self.d_inner, d_model, kernel_size=1, bias=bias)

    def _init_dt(self, dt_scale, dt_init, dt_min, dt_max, dt_init_floor):
        # weight init
        dt_init_std = (self.dt_rank ** -0.5) * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_projs_weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_projs_weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # bias init: softplus(bias) in [dt_min, dt_max]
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

    def forward_core(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, d_inner, H, W]
        return: y: [B, d_inner, H, W]
        """
        if selective_scan_fn is None:
            # 兜底：没有 selective_scan 就退化成“仅 DWConv 的全局混合”
            return x

        B, D, H, W = x.shape
        L = H * W
        device = x.device

        # 展平 raster 序列
        x_raster = x.reshape(B, D, L)  # [B,D,L]

        # 构造列序索引，不用 permute/transpose
        idx_col, inv_idx_col = _build_col_index(H, W, device=device)

        x_col = x_raster.index_select(dim=2, index=idx_col)          # [B,D,L] col-major
        x_raster_rev = torch.flip(x_raster, dims=[-1])               # [B,D,L]
        x_col_rev = torch.flip(x_col, dims=[-1])                     # [B,D,L]

        # K=4: row, col, row_rev, col_rev
        xs = torch.stack([x_raster, x_col, x_raster_rev, x_col_rev], dim=1)  # [B,K,D,L]

        # x_dbl: [B,K,out_dim,L]  out_dim = dt_rank + 2*d_state
        x_dbl = torch.einsum("bkdl,kod->bkol", xs.float(), self.x_proj_weight.float())

        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

        # dts: [B,K,D,L]  using dt_projs_weight [K,D,dt_rank]
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight.float())
        # add bias [K,D] -> [1,K,D,1]
        dts = dts + self.dt_projs_bias.float().view(1, self.K, D, 1)

        # reshape for selective_scan
        xs2 = xs.float().reshape(B, self.K * D, L)        # [B,KD,L]
        dts2 = dts.contiguous().float().reshape(B, self.K * D, L)

        Bs = Bs.float().reshape(B, self.K, self.d_state, L)
        Cs = Cs.float().reshape(B, self.K, self.d_state, L)

        Ds = self.Ds.float().view(-1)                     # [KD]
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # [KD,d_state]
        dt_bias = None  # 我们已经加到 dts 里了，这里不用 delta_bias

        out = selective_scan_fn(
            xs2, dts2,
            As, Bs, Cs, Ds,
            z=None,
            delta_bias=dt_bias,
            delta_softplus=True,
            return_last_state=False,
        )  # [B,KD,L]

        out_y = out.reshape(B, self.K, D, L)  # [B,K,D,L]

        y_row = out_y[:, 0]                                 # raster order
        y_col = out_y[:, 1]                                 # col-major
        y_row_rev = torch.flip(out_y[:, 2], dims=[-1])       # back to raster
        y_col_rev = torch.flip(out_y[:, 3], dims=[-1])       # back to col-major

        # col-major -> raster via inv index
        y_col_raster = y_col.index_select(dim=2, index=inv_idx_col)
        y_col_rev_raster = y_col_rev.index_select(dim=2, index=inv_idx_col)

        y = y_row + y_row_rev + y_col_raster + y_col_rev_raster  # [B,D,L]
        y = y.reshape(B, D, H, W)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]  (C=d_model)
        """
        # in proj -> split
        xz = self.in_proj(x)               # [B,2*d_inner,H,W]
        x_part, z_part = torch.chunk(xz, 2, dim=1)  # [B,d_inner,H,W] each

        # DWConv + SiLU
        x_part = self.act(self.conv2d(x_part))  # [B,d_inner,H,W]

        # SSM core (no permute)
        y = self.forward_core(x_part)           # [B,d_inner,H,W]

        # out norm, gating by z, out proj
        y = self.out_norm(y)
        y = y * F.silu(z_part)
        y = self.out_proj(y)                   # [B,d_model,H,W]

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
    """
    DCM Block 严格版（全程 NCHW，Mamba 分支内部也不 permute）

    Step1: 双流
      F_cnn = CNNResBlock(F_in)
      F_ssm = VSSBlockNCHW(F_in)

    Step2: 参考
      X_ref = F_cnn + F_ssm

    Step3: CSIM 互补融合
      W = CSIM(X_ref)
      F_fused = F_cnn * W + F_ssm * (1 - W)

    Step4: 残差输出
      F_out = F_fused + F_in
    """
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
        self.mamba_branch = VSSBlockNCHW(hidden_dim=channels, drop_path=drop_path, d_state=d_state, attn_drop_rate=attn_drop)
        self.csim_fusion = CSIMFusion(channels=channels, reduction=csim_reduction)

    def forward(self, F_in: torch.Tensor, return_weight: bool = False):
        F_cnn = self.cnn_branch(F_in)     # [B,C,H,W]
        F_ssm = self.mamba_branch(F_in)   # [B,C,H,W]

        X_ref = F_cnn + F_ssm

        F_fused, W = self.csim_fusion(F_cnn, F_ssm)  # W: [B,C,H,W]
        F_out = F_fused + F_in

        if return_weight:
            return F_out, W, X_ref, F_cnn, F_ssm
        return F_out


if __name__ == "__main__":
    B, C, H, W = 2, 96, 64, 64
    x = torch.randn(B, C, H, W)

    blk = DCMBlock(channels=C, csim_reduction=16, drop_path=0.0, d_state=16, attn_drop=0.0)
    y, w, *_ = blk(x, return_weight=True)
    print("out:", y.shape, "w:", w.shape)
