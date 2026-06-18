import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class IDRFM(nn.Module):
    """
    IDRFM: Inter-encoder Detail Refinement Fusion Module
    跨编码器细节残差融合模块

    输入:
      F_enc_i   : 当前层编码器特征      [B, C, H, W]
      F_dec_i   : 当前层解码器特征      [B, C, H, W]   (Identity Path)
      F_enc_prev: 上一层编码器特征(可选)[B, C/2, 2H, 2W] (i>1时提供；i=1时为None)

    输出:
      Out       : 纯净残差融合输出      [B, C, H, W]

    流程严格对应你给的文档:
      Stage 1 (i>1):
        X_high = Conv3x3(AvgPool(F_enc^{i-1}))   (无激活，线性对齐)
        X_low  = Conv1x1(F_enc^{i})              (无激活，线性对齐)
        F_mix  = X_high + X_low
        Att    = Sigmoid(Conv1x1(SiLU(F_mix)))
        E_refined = F_enc^{i} + (F_enc^{i} ⊙ Att)
      Stage 1 (i=1 or F_enc_prev is None):
        E_refined = F_enc^{i}

      Stage 2 (Scheme A):
        F_cat = Concat(E_refined, F_dec^{i})                 -> [B,2C,H,W]
        W_gate = Sigmoid(Conv1x1(GAP(F_cat)))                -> [B,2C,1,1]
        F_weighted = F_cat ⊙ W_gate
        F_correction = SiLU(Conv1x1(F_weighted))             -> [B,C,H,W]
        Out = F_dec^{i} + F_correction                        (无激活)
    """

    def __init__(self, channels: int, prev_channels: Optional[int] = None, att_mode: str = "spatial"):
        super().__init__()
        self.channels = channels
        self.prev_channels = prev_channels
        self.att_mode = att_mode

        # --- Stage1: high-res guide alignment (仅当存在 prev 时启用) ---
        if prev_channels is not None:
            # AvgPool(2) 把 2H×2W -> H×W，再把通道 prev_channels -> channels
            self.high_align = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=2),
                nn.Conv2d(prev_channels, channels, kernel_size=3, padding=1, bias=False)
            )
        else:
            self.high_align = None

        self.low_align = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # 空间注意力（严格“空间图”）：输出 [B,1,H,W]，再广播
        if att_mode == "spatial":
            self.att_conv = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        else:
            # 细粒度通道门控：输出 [B,C,H,W]
            self.att_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # --- Stage2: Scheme A residual fusion ---
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.corr = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True),
            nn.SiLU()
        )
        # # -------- Stage 1: Feature Alignment (Linear, no activation) --------
        # self.high_align = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)  # after pooling
        # self.low_align  = nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=False)
        #
        # # Attention generation: Att = Sigmoid(Conv1x1(SiLU(F_mix)))
        # att_out_ch = 1 if att_mode == "spatial" else channels
        # self.att_conv = nn.Conv2d(channels, att_out_ch, kernel_size=1, bias=True)
        # self.att_norm = norm_layer(att_out_ch) if norm_layer is not nn.Identity else nn.Identity()
        #
        # # -------- Stage 2: Scheme A Residual Fusion --------
        # # Global gating: W_gate = Sigmoid(Conv1x1(GAP(F_cat)))
        # # 默认不做 reduction，严格按文档“Conv1x1”即可；你要压参数可设 gate_reduction>1
        # mid_gate = max(1, (2 * channels) // gate_reduction)
        # if gate_reduction == 1:
        #     self.gate_mlp = nn.Conv2d(2 * channels, 2 * channels, kernel_size=1, bias=True)
        # else:
        #     self.gate_mlp = nn.Sequential(
        #         nn.Conv2d(2 * channels, mid_gate, kernel_size=1, bias=True),
        #         nn.SiLU(inplace=True),
        #         nn.Conv2d(mid_gate, 2 * channels, kernel_size=1, bias=True),
        #     )
        #
        # # Residual correction: Conv1x1(2C->C) + SiLU (activation inside residual branch)
        # self.corr_conv = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=True)

    @staticmethod
    def _gap(x: torch.Tensor) -> torch.Tensor:
        return torch.mean(x, dim=(2, 3), keepdim=True)

    def forward(self, F_enc_i: torch.Tensor, F_dec_i: torch.Tensor,
                F_enc_prev: Optional[torch.Tensor] = None) -> torch.Tensor:
        # -------- Stage1: detail refine --------
        if (F_enc_prev is None) or (self.high_align is None):
            E_refined = F_enc_i
        else:
            X_high = self.high_align(F_enc_prev)  # [B, C, H, W]
            X_low = self.low_align(F_enc_i)  # [B, C, H, W]
            F_mix = X_high + X_low
            Att = torch.sigmoid(self.att_conv(F.silu(F_mix)))  # [B,1,H,W] or [B,C,H,W]
            E_refined = F_enc_i + (F_enc_i * Att)

        # -------- Stage2: Scheme A residual fusion --------
        F_cat = torch.cat([E_refined, F_dec_i], dim=1)  # [B,2C,H,W]
        W_gate = self.gate(F_cat)  # [B,2C,1,1]
        F_weighted = F_cat * W_gate
        F_correction = self.corr(F_weighted)  # [B,C,H,W]
        Out = F_dec_i + F_correction
        return Out


if __name__ == "__main__":
    # quick test
    B, C, H, W = 2, 96, 64, 64
    mod = IDRFM(channels=C, att_mode="spatial")

    F_enc_i = torch.randn(B, C, H, W)
    F_dec_i = torch.randn(B, C, H, W)
    F_enc_prev = torch.randn(B, C, 2 * H, 2 * W)

    y1 = mod(F_enc_i, F_dec_i, F_enc_prev)   # standard mode
    y2 = mod(F_enc_i, F_dec_i, None)         # top-level mode

    print("standard:", y1.shape, "top:", y2.shape)
