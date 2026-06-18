# MPFCNet/model/blocks/sigm.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttentionStrict(nn.Module):
    """
    v = Concat(GAP(x), GMP(x)) -> 1x1 MLP -> Sigmoid
    输出: s [B, C, 1, 1]
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 2, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_avg = F.adaptive_avg_pool2d(x, 1)
        v_max = F.adaptive_max_pool2d(x, 1)
        v = torch.cat([v_avg, v_max], dim=1)  # [B, 2C, 1, 1]
        return self.mlp(v)                    # [B, C, 1, 1]


class AdaptiveDRFE(nn.Module):
    """
    Adaptive Depthwise Residual Feature Embedding
    N = stage_id
    - k=1: 用普通Conv3x3把 3 -> C
    - k>1: 用DWConv3x3把 C -> C (groups=C)
    输出 E_raw = I_proj + F_extract
    """
    def __init__(self, channels: int, stage_id: int):
        super().__init__()
        assert stage_id >= 1
        self.stage_id = stage_id

        self.proj = nn.Conv2d(3, channels, kernel_size=1, bias=False)

        layers = []
        # k=1: 3 -> C（用普通conv更稳，别用groups=3去硬凑）
        layers.append(nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        ))
        # k=2..N: C -> C（DWConv）
        for _ in range(1, stage_id):
            layers.append(nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ))
        self.extract = nn.Sequential(*layers)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        i_proj = self.proj(img)       # [B, C, H, W]
        f_extract = self.extract(img) # [B, C, H, W]
        return i_proj + f_extract     # [B, C, H, W]


class SIGM(nn.Module):
    """
    SIGM-DRFE-CA (无冗余版)
    输入:
      f_in:  [B, C, H, W]
      i_raw: [B, 3, H0, W0] (会被resize到H,W)
    输出:
      f_out: [B, C, H, W]
    """
    def __init__(
        self,
        channels: int,
        stage_id: int,
        reduction: int = 16,
        gate_channelwise: bool = True,  # True: G [B,C,H,W]; False: G [B,1,H,W]
    ):
        super().__init__()
        self.channels = channels
        self.stage_id = stage_id
        self.gate_channelwise = gate_channelwise

        # Step1 DRFE
        self.drfe = AdaptiveDRFE(channels, stage_id=stage_id)

        # Step2 CA
        self.ca = ChannelAttentionStrict(channels, reduction=reduction)

        # Step3 Fusion + Gate
        self.fusion = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)

        if gate_channelwise:
            self.gate = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, bias=True),
                nn.Sigmoid()
            )
        else:
            self.gate = nn.Sequential(
                nn.Conv2d(channels, 1, kernel_size=1, bias=True),
                nn.Sigmoid()
            )

    def forward(self, f_in: torch.Tensor, i_raw: torch.Tensor) -> torch.Tensor:
        # resize 原图到当前特征分辨率
        if i_raw.shape[2:] != f_in.shape[2:]:
            i_raw = F.interpolate(i_raw, size=f_in.shape[2:], mode="bilinear", align_corners=False)

        # Step1
        e_raw = self.drfe(i_raw)                # [B,C,H,W]

        # Step2
        s = self.ca(e_raw)                      # [B,C,1,1]
        e_refined = e_raw * s                   # [B,C,H,W]

        # Step3
        f_cat = torch.cat([f_in, e_refined], dim=1)  # [B,2C,H,W]
        f_main = self.fusion(f_cat)                  # [B,C,H,W]
        g = self.gate(f_main)                        # [B,C,H,W] or [B,1,H,W]
        if not self.gate_channelwise:
            g = g.expand_as(e_refined)

        # Step4
        f_out = f_main + g * e_refined
        return f_out
