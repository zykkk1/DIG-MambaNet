import torch
import torch.nn as nn
import torch.nn.functional as F


class DCSIM(nn.Module):
    """
    D-CSIM (Dual-Pooling Detail-Aware Cross-Scale Interaction Module)
    = 你的 D-CSIM / D-CSIM版 CSIM

    Input:
        X: [B, C, H, W]  (通常是 F_mid = F_cnn + F_ssm)
    Output:
        W: [B, C, H, W]  (融合权重图)

    严格流程对应：
      Step1: Dual Coordinate Pooling (AvgPool + MaxPool)
      Step2: Alignment & Concatenation (X_h, X_w^T -> concat on spatial)
      Step3: Shared Projection (Conv1x1: 2C -> C/r, no BN, SiLU)
      Step4: Split & Generate (Conv1x1 -> sigmoid) => g_h [B,C,H,1], g_w [B,C,1,W]
      Step5: Broadcast multiply => W = g_h * g_w  -> [B,C,H,W]
    """

    def __init__(self, channels: int, reduction: int = 16, gate_act: str = "sigmoid"):
        super().__init__()
        assert channels > 0
        self.channels = channels
        self.reduction = reduction

        mid_ch = max(1, channels // reduction)  # C/r

        # Shared Projection: 2C -> C/r
        self.shared_proj = nn.Conv2d(2 * channels, mid_ch, kernel_size=1, bias=True)

        # Two directional expansions: C/r -> C
        self.conv_h = nn.Conv2d(mid_ch, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid_ch, channels, kernel_size=1, bias=True)

        self.act = nn.SiLU(inplace=True)
        self.gate = nn.Sigmoid() if gate_act == "sigmoid" else nn.Hardsigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        return W: [B, C, H, W]
        """
        B, C, H, W = x.shape
        assert C == self.channels, f"channels mismatch: got {C}, expected {self.channels}"

        # -----------------------------
        # Step 1: Dual Coordinate Pooling
        # -----------------------------
        # H-aware: pool along width -> [B,C,H,1]
        x_h_avg = torch.mean(x, dim=3, keepdim=True)
        x_h_max = torch.amax(x, dim=3, keepdim=True)
        x_h = torch.cat([x_h_avg, x_h_max], dim=1)  # [B,2C,H,1]

        # W-aware: pool along height -> [B,C,1,W]
        x_w_avg = torch.mean(x, dim=2, keepdim=True)
        x_w_max = torch.amax(x, dim=2, keepdim=True)
        x_w = torch.cat([x_w_avg, x_w_max], dim=1)  # [B,2C,1,W]

        # -----------------------------
        # Step 2: Alignment & Concatenation
        # -----------------------------
        # transpose width branch to [B,2C,W,1] so we can concat on "spatial" dim=2
        x_w_t = x_w.permute(0, 1, 3, 2)             # [B,2C,W,1]
        x_cat = torch.cat([x_h, x_w_t], dim=2)      # [B,2C,H+W,1]

        # -----------------------------
        # Step 3: Shared Projection (no BN, SiLU)
        # -----------------------------
        x_mid = self.act(self.shared_proj(x_cat))   # [B,C/r,H+W,1]

        # -----------------------------
        # Step 4: Split & Generate
        # -----------------------------
        x_h_mid, x_w_mid = torch.split(x_mid, [H, W], dim=2)    # [B,C/r,H,1], [B,C/r,W,1]
        x_w_mid = x_w_mid.permute(0, 1, 3, 2)                   # [B,C/r,1,W]

        g_h = self.gate(self.conv_h(x_h_mid))                   # [B,C,H,1]
        g_w = self.gate(self.conv_w(x_w_mid))                   # [B,C,1,W]

        # -----------------------------
        # Step 5: Global Coordinate Weight (broadcast multiply)
        # -----------------------------
        w_coord = g_h * g_w                                     # broadcast -> [B,C,H,W]
        return w_coord


class CSIMFusion(nn.Module):
    """
    方便你直接在 DCM Block 里用的“互补融合”封装：
      F_mid = F_cnn + F_ssm
      W = DCSIM(F_mid)
      F_fused = F_cnn ⊙ W + F_ssm ⊙ (1 - W)
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.att = DCSIM(channels, reduction=reduction)

    def forward(self, f_cnn: torch.Tensor, f_ssm: torch.Tensor):
        assert f_cnn.shape == f_ssm.shape
        f_mid = f_cnn + f_ssm
        w = self.att(f_mid)
        f_fused = f_cnn * w + f_ssm * (1.0 - w)
        return f_fused, w


if __name__ == "__main__":
    B, C, H, W = 2, 96, 64, 64
    f_cnn = torch.randn(B, C, H, W)
    f_ssm = torch.randn(B, C, H, W)

    fusion = CSIMFusion(channels=C, reduction=16)
    out, w = fusion(f_cnn, f_ssm)
    print(out.shape, w.shape)  # [2,96,64,64] [2,96,64,64]
