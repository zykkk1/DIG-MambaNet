# MPFCNet/model/blocks/sigm.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """
    LN over channel dimension for each spatial location (NCHW).
    统计用 fp32，输出回输入 dtype，适合小 batch。
    """
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        mean = x_f.mean(dim=1, keepdim=True)
        var = (x_f - mean).pow(2).mean(dim=1, keepdim=True)
        x_n = (x_f - mean) / torch.sqrt(var + self.eps)
        x_n = x_n.to(dtype)
        return x_n * self.weight.to(dtype) + self.bias.to(dtype)


class ChannelAttentionStrict(nn.Module):
    """
    v = Concat(GAP(x), GMP(x)) -> 1x1 MLP -> Sigmoid
    输出: s [B, C, 1, 1]
    使用 bias=True，避免去 BN 后表达力不足。
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 2, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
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
    - k=1: 普通Conv3x3把 3 -> C（强通道混合，更稳）
    - k>1: DWConv3x3把 C -> C (groups=C) 堆叠扩大有效感受野
    归一化：用 LN2d 替换 BN（小 batch 更稳）
    输出：E_raw = I_proj + F_extract
    """
    def __init__(self, channels: int, stage_id: int, eps: float = 1e-6):
        super().__init__()
        if stage_id < 1:
            raise ValueError(f"stage_id must be >= 1, got {stage_id}")
        self.stage_id = stage_id
        self.channels = channels

        # Projection shortcut (3 -> C)
        self.proj = nn.Conv2d(3, channels, kernel_size=1, bias=True)

        layers = []

        # k=1: 3 -> C (standard conv, channel mixing)
        layers.append(nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=True),
            LayerNorm2d(channels, eps=eps),
            nn.ReLU(inplace=True),
        ))

        # k=2..N: C -> C (DWConv)
        for _ in range(1, stage_id):
            layers.append(nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=True),
                LayerNorm2d(channels, eps=eps),
                nn.ReLU(inplace=True),
            ))

        self.extract = nn.Sequential(*layers)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        i_proj = self.proj(img)        # [B, C, H, W]
        f_extract = self.extract(img)  # [B, C, H, W]
        return i_proj + f_extract      # [B, C, H, W]


class SIGM(nn.Module):
    """
    SIGM-DRFE-CA (LN版 + Gate bias init)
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
        gate_channelwise: bool = True,   # True: G [B,C,H,W]; False: G [B,1,H,W]
        gate_bias_init: float = -2.0,    # 负偏置让初期少注入，训练更稳（可改 -3.0 更保守）
        ln_eps: float = 1e-6,
    ):
        super().__init__()
        self.channels = channels
        self.stage_id = stage_id
        self.gate_channelwise = gate_channelwise

        # Step1 DRFE
        self.drfe = AdaptiveDRFE(channels, stage_id=stage_id, eps=ln_eps)

        # Step2 CA
        self.ca = ChannelAttentionStrict(channels, reduction=reduction)

        # Step3 Fusion + Gate
        self.fusion = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)

        if gate_channelwise:
            gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        else:
            gate_conv = nn.Conv2d(channels, 1, kernel_size=1, bias=True)

        # ✅ Gate bias 初始化为负值：初期 g≈0.1~0.2，避免过注入/饱和
        nn.init.constant_(gate_conv.bias, gate_bias_init)

        self.gate = nn.Sequential(
            gate_conv,
            nn.Sigmoid()
        )

    def forward(self, f_in: torch.Tensor, i_raw: torch.Tensor) -> torch.Tensor:
        if f_in.dim() != 4 or i_raw.dim() != 4:
            raise ValueError(f"SIGM expects 4D tensors, got f_in={tuple(f_in.shape)}, i_raw={tuple(i_raw.shape)}")
        if f_in.shape[1] != self.channels:
            raise ValueError(f"channels mismatch: got {f_in.shape[1]}, expected {self.channels}")

        # resize 原图到当前特征分辨率
        if i_raw.shape[2:] != f_in.shape[2:]:
            i_raw = F.interpolate(i_raw, size=f_in.shape[2:], mode="bilinear", align_corners=False)

        # Step1: DRFE
        e_raw = self.drfe(i_raw)                 # [B,C,H,W]

        # Step2: Channel Attention
        s = self.ca(e_raw)                       # [B,C,1,1]
        e_refined = e_raw * s                    # [B,C,H,W]

        # Step3: Fusion + Gate
        f_cat = torch.cat([f_in, e_refined], dim=1)  # [B,2C,H,W]
        f_main = self.fusion(f_cat)                  # [B,C,H,W]
        g = self.gate(f_main)                        # [B,C,H,W] or [B,1,H,W]
        if not self.gate_channelwise:
            g = g.expand_as(e_refined)

        # Step4: Selective Injection
        f_out = f_main + g * e_refined
        return f_out


if __name__ == "__main__":
    B, C, H, W = 2, 96, 64, 64
    sigm = SIGM(channels=C, stage_id=2, reduction=16, gate_channelwise=True, gate_bias_init=-2.0)

    f_in = torch.randn(B, C, H, W)
    i_raw = torch.randn(B, 3, 256, 256)

    y = sigm(f_in, i_raw)
    print("out:", y.shape)  # [B, C, H, W]
