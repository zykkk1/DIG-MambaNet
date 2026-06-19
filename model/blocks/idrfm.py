import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class IDRFM(nn.Module):
    """
    IDRFM: Inter-encoder Detail Refinement Fusion Module
    适配 Patch Merging: 分辨率减半、通道翻倍
    - 当前层:  F_enc_i   [B, C,   H,  W]
    - 上一层:  F_enc_prev[B, C/2, 2H, 2W]  (i>1时提供)
    - 解码器:  F_dec_i   [B, C,   H,  W]

    Stage1(i>1):
      X_high = Conv3x3(AvgPool2d(F_enc_prev))   : [B, C, H, W]   (线性对齐)
      X_low  = Conv1x1(F_enc_i)                 : [B, C, H, W]   (线性对齐)
      F_mix  = X_high + X_low
      Att    = Sigmoid(Conv1x1(SiLU(F_mix)))    : [B,1,H,W] or [B,C,H,W]
      E_refined = F_enc_i + (F_enc_i ⊙ Att)

    Stage1(i=1):
      E_refined = F_enc_i

    Stage2 (Scheme A):
      F_cat = Concat(E_refined, F_dec_i)        : [B,2C,H,W]
      W_gate = Sigmoid(Conv1x1(GAP(F_cat)))     : [B,2C,1,1]
      F_correction = SiLU(Conv1x1(F_cat ⊙ W_gate)) : [B,C,H,W]
      Out = F_dec_i + F_correction              (无激活)
    """

    def __init__(
        self,
        channels: int,
        prev_channels: Optional[int] = None,   # 按 patch merging: prev_channels = channels // 2
        att_mode: str = "spatial",             # "spatial" -> [B,1,H,W]；"channel" -> [B,C,H,W]
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be > 0, got {channels}")
        if att_mode not in ("spatial", "channel"):
            raise ValueError(f"att_mode must be 'spatial' or 'channel', got {att_mode}")

        self.channels = channels
        self.prev_channels = prev_channels
        self.att_mode = att_mode

        # --- Stage1: alignment (Bias-Only, No BN) ---
        if prev_channels is not None:
            self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
            self.high_align = nn.Conv2d(prev_channels, channels, kernel_size=3, padding=1, bias=True)
        else:
            self.pool = None
            self.high_align = None

        self.low_align = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        att_out_ch = 1 if att_mode == "spatial" else channels
        self.att_conv = nn.Conv2d(channels, att_out_ch, kernel_size=1, bias=True)

        # --- Stage2: Scheme A ---
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.corr = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True)
        )

    def forward(
        self,
        F_enc_i: torch.Tensor,
        F_dec_i: torch.Tensor,
        F_enc_prev: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        if F_enc_i.dim() != 4 or F_dec_i.dim() != 4:
            raise ValueError(f"expects 4D [B,C,H,W], got enc={tuple(F_enc_i.shape)} dec={tuple(F_dec_i.shape)}")
        if F_enc_i.shape != F_dec_i.shape:
            raise ValueError(f"enc/dec shape mismatch: enc={tuple(F_enc_i.shape)} dec={tuple(F_dec_i.shape)}")
        if F_enc_i.shape[1] != self.channels:
            raise ValueError(f"channels mismatch: got {F_enc_i.shape[1]}, expected {self.channels}")

        B, C, H, W = F_enc_i.shape

        # -------- Stage1: detail refine --------
        if (F_enc_prev is None) or (self.high_align is None):
            E_refined = F_enc_i
        else:
            if self.prev_channels is None:
                raise ValueError("prev_channels is None but F_enc_prev is provided.")
            if F_enc_prev.dim() != 4:
                raise ValueError(f"F_enc_prev must be 4D, got {tuple(F_enc_prev.shape)}")
            if F_enc_prev.shape[0] != B:
                raise ValueError(f"batch mismatch: prev={F_enc_prev.shape[0]} vs cur={B}")
            if F_enc_prev.shape[1] != self.prev_channels:
                raise ValueError(f"prev_channels mismatch: got {F_enc_prev.shape[1]}, expected {self.prev_channels}")

            # 期望严格 2H×2W；若遇到奇数尺寸/裁剪导致不严格，做兜底对齐
            if (F_enc_prev.shape[2] == 2 * H) and (F_enc_prev.shape[3] == 2 * W):
                prev_ds = self.pool(F_enc_prev)  # [B,C/2,H,W]
            else:
                # 语义上更接近“平均下采样”的兜底方式
                prev_ds = F.interpolate(F_enc_prev, size=(H, W), mode="area")

            X_high = self.high_align(prev_ds)   # [B,C,H,W]
            X_low  = self.low_align(F_enc_i)    # [B,C,H,W]
            F_mix  = X_high + X_low

            Att = torch.sigmoid(self.att_conv(F.silu(F_mix)))  # [B,1,H,W] or [B,C,H,W]
            E_refined = F_enc_i + (F_enc_i * Att)              # 按你文档严格实现

        # -------- Stage2: Scheme A residual fusion --------
        F_cat = torch.cat([E_refined, F_dec_i], dim=1)  # [B,2C,H,W]
        W_gate = self.gate(F_cat)                       # [B,2C,1,1]
        F_weighted = F_cat * W_gate
        F_correction = self.corr(F_weighted)            # [B,C,H,W]
        Out = F_dec_i + F_correction
        return Out
