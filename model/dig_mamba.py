# model/dig_mamba.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .SCMIAttention import TripletAttention
from .blocks.dcm_block import DCMBlock
from .blocks.sigm import SIGM
from .blocks.idrfm import IDRFM


class CompositeBlock(nn.Module):
    def __init__(self, in_channel, out_channel, b=False, z=False):
        super(CompositeBlock, self).__init__()

        # 通道调整层（保留）
        self.conv1x1 = nn.Conv2d(in_channel, out_channel, 1)

        # 第一层卷积：标准3x3卷积
        self.conv3x3_1 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

        # 第二层卷积：引入空洞卷积增强感受野（多尺度感知）
        self.conv3x3_2 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=2, dilation=2),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

        # 新增轻量边界引导卷积
        self.edge_conv = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Sigmoid()  # 生成边界权重图
        )

        # TripletAttention（保留）
        self.attention = TripletAttention(out_channel)

        # 小幅增强激活
        self.final_act = nn.GELU()

    def forward(self, x):
        w4 = self.conv1x1(x)                # 通道调整
        w3 = self.conv3x3_1(w4) + w4        # 局部特征提取
        w2 = self.conv3x3_2(w3)             # 引入空洞卷积，多尺度语义

        w = w4 + w2 + w3                    # 层间融合

        # 边界权重增强（轻量边缘引导）
        edge_weight = self.edge_conv(w)
        w = w * (1 + edge_weight)           # 边界细节增强

        # 注意力增强
        w = self.attention(w)

        # 更平滑的非线性激活
        output = self.final_act(w)
        return output
# -------------------------
# Utils: LayerNorm2d (NCHW)
# -------------------------
class LayerNorm2d(nn.Module):
    """
    LN over channel dimension for each spatial location (NCHW).
    用 fp32 统计，适配小 batch，更稳。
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


def _pad_to_multiple(x: torch.Tensor, multiple: int = 32) -> Tuple[torch.Tensor, int, int]:
    """
    将输入 pad 到 H,W 都是 multiple 的倍数，pad 在右侧和下侧。
    返回 pad 后张量以及原始 H,W（用于最后裁剪回原尺寸）。
    """
    B, C, H, W = x.shape
    pad_h = (multiple - (H % multiple)) % multiple
    pad_w = (multiple - (W % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, H, W
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0)
    return x, H, W


# -------------------------
# Encoder blocks
# -------------------------
class PatchEmbed(nn.Module):
    """Patch Embedding: 4x downsample, NCHW -> NCHW"""
    def __init__(self, in_chans: int = 3, embed_dim: int = 64, patch_size: int = 4, eps: float = 1e-6):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)
        self.norm = LayerNorm2d(embed_dim, eps=eps)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.act(self.norm(x))
        return x  # [B, C, H/4, W/4]


class PatchMerging(nn.Module):
    """Patch Merging: 2x downsample, C -> 2C, NCHW -> NCHW"""
    def __init__(self, in_chans: int, eps: float = 1e-6):
        super().__init__()
        self.conv = nn.Conv2d(in_chans, in_chans * 2, kernel_size=2, stride=2, bias=True)
        self.norm = LayerNorm2d(in_chans * 2, eps=eps)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.act(self.norm(x))
        return x  # [B, 2C, H/2, W/2]


# -------------------------
# Decoder blocks
# -------------------------
class ResConvBlock(nn.Module):
    """
    轻量卷积块（Res Conv Block）
    1x1 Conv -> LN -> GELU -> DWConv 3x3 -> LN -> GELU -> 1x1 Conv -> LN -> Residual Add
    小 batch 下不使用 BN。
    """
    def __init__(self, channels: int, expand_ratio: int = 2, eps: float = 1e-6):
        super().__init__()
        mid = channels * expand_ratio

        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.n1 = LayerNorm2d(mid, eps=eps)

        self.dw = nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=True)
        self.n2 = LayerNorm2d(mid, eps=eps)

        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.n3 = LayerNorm2d(channels, eps=eps)

        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.act(self.n1(self.pw1(x)))
        x = self.act(self.n2(self.dw(x)))
        x = self.n3(self.pw2(x))
        return x + identity


class UpConv(nn.Module):
    """Transposed Conv upsample: 2x, C -> C/2"""
    def __init__(self, in_chans: int, eps: float = 1e-6):
        super().__init__()
        out_chans = in_chans // 2
        self.up = nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2, bias=True)
        self.norm = LayerNorm2d(out_chans, eps=eps)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.act(self.norm(x))
        return x


class FinalUp(nn.Module):
    """Final 4x upsample: H/4 -> H, C stays"""
    def __init__(self, chans: int, eps: float = 1e-6):
        super().__init__()
        self.up = nn.ConvTranspose2d(chans, chans, kernel_size=4, stride=4, bias=True)
        self.norm = LayerNorm2d(chans, eps=eps)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.act(self.norm(x))
        return x


class DIGMamba(nn.Module):
    """
    Lightweight DIG Mamba (最终版，NCHW)

    输出约定:
      forward 直接返回 logits: [B, out_chans, H, W]
      sigmoid / threshold / metrics 由 train/test/eval 脚本处理
    """
    def __init__(
        self,
        in_chans: int = 3,
        base_chans: int = 64,
        csim_reduction: int = 16,
        d_state: int = 16,
        drop_path: float = 0.0,
        attn_drop: float = 0.0,
        out_chans: int = 1,
        ln_eps: float = 1e-6,
        pad_to_multiple: int = 32,      # 32 是你网络整体下采样倍率
        sigm_gate_bias_init: float = -2.0,
    ):
        super().__init__()
        self.pad_to_multiple = pad_to_multiple

        # ---------------- Encoder channels ----------------
        C1, C2, C3, C4 = base_chans, base_chans * 2, base_chans * 4, base_chans * 8  # 64,128,256,512

        # ---------------- Encoder stem & merging ----------------
        self.patch_embed = PatchEmbed(in_chans=in_chans, embed_dim=C1, patch_size=4, eps=ln_eps)
        self.merge1 = PatchMerging(C1, eps=ln_eps)
        self.merge2 = PatchMerging(C2, eps=ln_eps)
        self.merge3 = PatchMerging(C3, eps=ln_eps)

        # ---------------- Encoder DCM ----------------
        # 假设你的 DCMBlock 内部已使用 LN，且已去掉“外残差”
        self.dcm1 = DCMBlock(channels=C1, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)
        self.dcm2 = DCMBlock(channels=C2, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)
        self.dcm3 = DCMBlock(channels=C3, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)
        self.dcm4 = DCMBlock(channels=C4, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)

        # ---------------- SIGM (stage 1-3 only) ----------------
        # 这里默认你用的是 LN 版 SIGM（带 gate_bias_init），否则就把 gate_bias_init 参数删掉
        self.sigm1 = SIGM(channels=C1, stage_id=1, reduction=16, gate_channelwise=True, gate_bias_init=sigm_gate_bias_init)
        self.sigm2 = SIGM(channels=C2, stage_id=2, reduction=16, gate_channelwise=True, gate_bias_init=sigm_gate_bias_init)
        self.sigm3 = SIGM(channels=C3, stage_id=3, reduction=16, gate_channelwise=True, gate_bias_init=sigm_gate_bias_init)

        # ---------------- Decoder conv blocks ----------------
        self.dec4 = CompositeBlock(C4, C4)
        self.dec3 = CompositeBlock(C3, C3)
        self.dec2 = CompositeBlock(C2, C2)
        self.dec1 = CompositeBlock(C1, C1)
        # self.dec4 = ResConvBlock(C4, eps=ln_eps)
        # self.dec3 = ResConvBlock(C3, eps=ln_eps)
        # self.dec2 = ResConvBlock(C2, eps=ln_eps)
        # self.dec1 = ResConvBlock(C1, eps=ln_eps)

        # ---------------- IDRFM (固定签名: (enc_cur, dec, enc_prev)) ----------------
        # 你给的 IDRFM 适配 patch merging:
        #   idrfm4: enc_cur=E4 (512,H/32), enc_prev=E3 (256,H/16)
        self.idrfm4 = IDRFM(channels=C4, prev_channels=C3, att_mode="spatial")
        self.idrfm3 = IDRFM(channels=C3, prev_channels=C2, att_mode="spatial")
        self.idrfm2 = IDRFM(channels=C2, prev_channels=C1, att_mode="spatial")
        self.idrfm1 = IDRFM(channels=C1, prev_channels=None, att_mode="spatial")  # top, no prev

        # ---------------- Upsampling ----------------
        self.up4 = UpConv(C4, eps=ln_eps)  # 512 -> 256, H/32 -> H/16
        self.up3 = UpConv(C3, eps=ln_eps)  # 256 -> 128, H/16 -> H/8
        self.up2 = UpConv(C2, eps=ln_eps)  # 128 -> 64,  H/8  -> H/4

        # ---------------- Head ----------------
        self.final_up = FinalUp(C1, eps=ln_eps)        # H/4 -> H
        self.head = nn.Conv2d(C1, out_chans, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, H, W]
        return logits: [B, out_chans, H, W]
        """
        if x.dim() != 4:
            raise ValueError(f"expect 4D input [B,3,H,W], got {tuple(x.shape)}")

        # pad to avoid shape mismatch when H/W not multiple of 32
        if self.pad_to_multiple and self.pad_to_multiple > 1:
            x_pad, H0, W0 = _pad_to_multiple(x, multiple=self.pad_to_multiple)
        else:
            x_pad, H0, W0 = x, x.shape[2], x.shape[3]

        img = x_pad  # raw image for SIGM injection

        # ===== Encoder Stage 1 (H/4, C1) =====
        x1_in = self.patch_embed(img)   # [B,C1,H/4,W/4]
        e1 = self.dcm1(x1_in)           # E1
        x1 = self.sigm1(e1, img)        # -> next input

        # ===== Encoder Stage 2 (H/8, C2) =====
        x2_in = self.merge1(x1)
        e2 = self.dcm2(x2_in)
        x2 = self.sigm2(e2, img)

        # ===== Encoder Stage 3 (H/16, C3) =====
        x3_in = self.merge2(x2)
        e3 = self.dcm3(x3_in)
        x3 = self.sigm3(e3, img)

        # ===== Encoder Stage 4 (H/32, C4) =====
        x4_in = self.merge3(x3)
        e4 = self.dcm4(x4_in)           # no SIGM

        # ===== Decoder Step 1: H/32 -> H/16 =====
        d4 = self.dec4(e4)
        f4 = self.idrfm4(e4, d4, e3)    # (enc_cur, dec, enc_prev)
        x = self.up4(f4)                # [B, C3, H/16, W/16]

        # ===== Decoder Step 2: H/16 -> H/8 =====
        d3 = self.dec3(x)
        f3 = self.idrfm3(e3, d3, e2)
        x = self.up3(f3)                # [B, C2, H/8, W/8]

        # ===== Decoder Step 3: H/8 -> H/4 =====
        d2 = self.dec2(x)
        f2 = self.idrfm2(e2, d2, e1)
        x = self.up2(f2)                # [B, C1, H/4, W/4]

        # ===== Decoder Step 4: top (H/4) =====
        d1 = self.dec1(x)
        f1 = self.idrfm1(e1, d1, None)

        # ===== Output logits =====
        x = self.final_up(f1)           # [B, C1, H, W] (pad后)
        logits = self.head(x)           # [B, out_chans, H, W]

        # crop back to original size
        logits = logits[..., :H0, :W0]
        return logits


if __name__ == "__main__":
    model = DIGMamba(in_chans=3, base_chans=64, out_chans=1)
    inp = torch.randn(2, 3, 257, 259)  # 故意用非 32 倍数测试 pad/crop
    out = model(inp)
    print(out.shape)  # [2,1,257,259]