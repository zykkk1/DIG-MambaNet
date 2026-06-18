# model/dig_mamba.py
import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

try:
    from .blocks.dcm_block import DCMBlock
    from .blocks.sigm import SIGM
    from .blocks.idrfm import IDRFM
except ImportError:
    from blocks.dcm_block import DCMBlock
    from blocks.sigm import SIGM
    from blocks.idrfm import IDRFM


class PatchEmbed(nn.Module):
    """Patch Embedding: 4x downsample, NCHW -> NCHW"""
    def __init__(self, in_chans: int = 3, embed_dim: int = 64, patch_size: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.bn = nn.BatchNorm2d(embed_dim)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.act(self.bn(x))
        return x  # [B, C, H/4, W/4]


class PatchMerging(nn.Module):
    """Patch Merging: 2x downsample, C -> 2C, NCHW -> NCHW"""
    def __init__(self, in_chans: int):
        super().__init__()
        self.conv = nn.Conv2d(in_chans, in_chans * 2, kernel_size=2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(in_chans * 2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.act(self.bn(x))
        return x  # [B, 2C, H/2, W/2]


class ResConvBlock(nn.Module):
    """
    轻量卷积块（Res Conv Block）
    1x1 Conv -> DWConv 3x3 -> GELU -> 1x1 Conv -> Residual Add
    """
    def __init__(self, channels: int, expand_ratio: int = 2):
        super().__init__()
        mid = channels * expand_ratio

        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)

        self.dw = nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)

        self.act = nn.GELU()

        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.bn1(self.pw1(x))
        x = self.bn2(self.dw(x))
        x = self.act(x)
        x = self.bn3(self.pw2(x))
        return x + identity


class UpConv(nn.Module):
    """Transposed Conv upsample: 2x, C -> C/2"""
    def __init__(self, in_chans: int):
        super().__init__()
        out_chans = in_chans // 2
        self.up = nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(out_chans)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.act(self.bn(x))
        return x


class FinalUp(nn.Module):
    """Final 4x upsample: H/4 -> H, C stays"""
    def __init__(self, chans: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(chans, chans, kernel_size=4, stride=4, bias=False)
        self.bn = nn.BatchNorm2d(chans)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.act(self.bn(x))
        return x


class DIGMamba(nn.Module):
    """
    Lightweight DIG Mamba (最终版，NCHW)

    Encoder:
      PatchEmbed -> DCM1 -> SIGM1
      PatchMerge -> DCM2 -> SIGM2
      PatchMerge -> DCM3 -> SIGM3
      PatchMerge -> DCM4 (no SIGM)

    Decoder (高分辨率引导 IDRFM):
      E4 -> ResConv -> IDRFM(D4, E4, E3) -> Up -> ...
      -> ResConv -> IDRFM(D3, E3, E2) -> Up -> ...
      -> ResConv -> IDRFM(D2, E2, E1) -> Up -> ...
      -> ResConv -> IDRFM(D1, E1, None)

    Output:
      FinalUp(4x) -> 1x1 -> Sigmoid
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
    ):
        super().__init__()

        # ---------------- Encoder ----------------
        C1, C2, C3, C4 = base_chans, base_chans * 2, base_chans * 4, base_chans * 8  # 64,128,256,512

        self.patch_embed = PatchEmbed(in_chans=in_chans, embed_dim=C1, patch_size=4)
        self.merge1 = PatchMerging(C1)
        self.merge2 = PatchMerging(C2)
        self.merge3 = PatchMerging(C3)

        self.dcm1 = DCMBlock(channels=C1, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)
        self.dcm2 = DCMBlock(channels=C2, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)
        self.dcm3 = DCMBlock(channels=C3, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)
        self.dcm4 = DCMBlock(channels=C4, csim_reduction=csim_reduction, drop_path=drop_path, d_state=d_state, attn_drop=attn_drop)

        # SIGM：只在前 3 个 stage 使用
        # 兼容你 sigm.py 里可能用 stage 或 stage_id 命名
        self.sigm1 = self._build_sigm(C1, stage=1)
        self.sigm2 = self._build_sigm(C2, stage=2)
        self.sigm3 = self._build_sigm(C3, stage=3)

        # ---------------- Decoder ----------------
        self.dec4 = ResConvBlock(C4)
        self.dec3 = ResConvBlock(C3)
        self.dec2 = ResConvBlock(C2)
        self.dec1 = ResConvBlock(C1)

        # 将高分辨率引导特征的通道对齐到当前层通道

        # 每一层一个 IDRFM（都输出当前层通道数）
        self.idrfm4 = IDRFM(channels=512, prev_channels=256, att_mode="spatial")
        self.idrfm3 = IDRFM(channels=256, prev_channels=128, att_mode="spatial")
        self.idrfm2 = IDRFM(channels=128, prev_channels=64, att_mode="spatial")
        self.idrfm1 = IDRFM(channels=64, prev_channels=None, att_mode="spatial")  # 顶层无prev

        self.up4 = UpConv(C4)  # 512 -> 256, H/32 -> H/16
        self.up3 = UpConv(C3)  # 256 -> 128, H/16 -> H/8
        self.up2 = UpConv(C2)  # 128 -> 64,  H/8  -> H/4

        # ---------------- Head ----------------
        self.final_up = FinalUp(C1)                 # H/4 -> H
        self.head = nn.Conv2d(C1, out_chans, 1)     # -> 1
        self.out_act = nn.Sigmoid()

    @staticmethod
    def _build_sigm(channels: int, stage: int):
        # stage=1/2/3 对应 stage_id
        return SIGM(channels=channels, stage_id=stage, reduction=16, gate_channelwise=True)

    @staticmethod
    def _call_idrfm(idrfm: nn.Module, f_dec: torch.Tensor, f_enc_cur: torch.Tensor, f_enc_prev: Optional[torch.Tensor]):
        """
        适配不同 IDRFM 实现的 forward 参数顺序。
        你 blocks/idrfm.py 如果严格按文档，一般是 (F_enc_i, F_dec_i, F_enc_prev=None) 或 (F_dec_i, F_enc_i, F_enc_prev)
        这里做多路 try，确保你不用改其它文件也能跑通。
        """
        # 1) (enc_cur, dec, enc_prev)
        try:
            return idrfm(f_enc_cur, f_dec, f_enc_prev)
        except TypeError:
            pass
        # 2) (dec, enc_cur, enc_prev)
        try:
            return idrfm(f_dec, f_enc_cur, f_enc_prev)
        except TypeError:
            pass
        # 3) (enc_cur, dec)
        if f_enc_prev is None:
            try:
                return idrfm(f_enc_cur, f_dec)
            except TypeError:
                pass
            try:
                return idrfm(f_dec, f_enc_cur)
            except TypeError:
                pass
        raise RuntimeError("IDRFM forward 参数签名不匹配，请把 blocks/idrfm.py 的 forward 发我，我按你的实际签名改一次。")

    def forward(self, x: torch.Tensor, return_logits: bool = False):
        """
        x: [B,3,H,W]
        return: [B,1,H,W]
        """
        img = x

        # ===== Encoder Stage 1 =====
        x1_in = self.patch_embed(img)          # [B,64,H/4,W/4]
        e1 = self.dcm1(x1_in)                  # E1
        x1 = self.sigm1(e1, img)               # 注入细节，作为下一层输入

        # ===== Encoder Stage 2 =====
        x2_in = self.merge1(x1)                # [B,128,H/8,W/8]
        e2 = self.dcm2(x2_in)                  # E2
        x2 = self.sigm2(e2, img)

        # ===== Encoder Stage 3 =====
        x3_in = self.merge2(x2)                # [B,256,H/16,W/16]
        e3 = self.dcm3(x3_in)                  # E3
        x3 = self.sigm3(e3, img)

        # ===== Encoder Stage 4 (Bottleneck) =====
        x4_in = self.merge3(x3)                # [B,512,H/32,W/32]
        e4 = self.dcm4(x4_in)                  # E4 (no SIGM)

        # ===== Decoder Step 1: H/32 -> H/16 =====
        d4 = self.dec4(e4)
        f4 = self._call_idrfm(self.idrfm4, d4, e4, e3)
        x = self.up4(f4)                       # [B,256,H/16,W/16]

        # ===== Decoder Step 2: H/16 -> H/8 =====
        d3 = self.dec3(x)
        f3 = self._call_idrfm(self.idrfm3, d3, e3, e2)
        x = self.up3(f3)                       # [B,128,H/8,W/8]

        # ===== Decoder Step 3: H/8 -> H/4 =====
        d2 = self.dec2(x)
        f2 = self._call_idrfm(self.idrfm2, d2, e2, e1)
        x = self.up2(f2)                       # [B,64,H/4,W/4]

        # ===== Decoder Step 4: Top (H/4) =====
        d1 = self.dec1(x)
        f1 = self._call_idrfm(self.idrfm1, d1, e1, None)

        # # ===== Output =====
        # x = self.final_up(f1)                  # [B,64,H,W]
        # logits = self.head(x)                  # [B,1,H,W]
        # if return_logits:
        #     return logits
        # return self.out_act(logits)
        # ===== Output =====
        x = self.final_up(f1)  # [B,64,H,W]
        logits = self.head(x)  # [B,1,H,W]
        return logits



if __name__ == "__main__":
    # quick check
    model = DIGMamba(in_chans=3, base_chans=64, out_chans=1)
    inp = torch.randn(2, 3, 256, 256)
    out = model(inp)
    print(out.shape)  # [2,1,256,256]
