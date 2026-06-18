import numpy as np
from matplotlib import transforms
import torch
import torch.nn as nn
from torchsummary import summary

class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat( (torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1 )

class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0,
        dilation=1, groups=1, relu=True, bn=True,bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size,
            stride=stride, padding=padding, dilation=dilation, groups=groups)
        self.bn = nn.BatchNorm2d(out_planes, momentum=0.01) \
            if bn else None
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_planes,in_planes//2,kernel_size=3,padding=1,groups=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_planes,out_planes,kernel_size=3,padding=1,groups=1)
        )
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        # x = self.conv2(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class AttentionGate(nn.Module):
    def __init__(self):
        super(AttentionGate,self).__init__()
        kernel_size = 7
        self.compress = ZPool()
        self.conv = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2, relu=False)

    def forward(self,x):
        # 1.经过Z-Pool层
        x_compress = self.compress(x)   # channel = 2 ， 所以BasicConv的in_channel = 2
        # 2.经过卷积+BN层+sigmoid
        x_out = self.conv(x_compress)
        scale = torch.sigmoid_(x_out)
        return x * scale

class CSCLayer(nn.Module):
    def __init__(self, channel, reduction=2):
        super(CSCLayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1),
            nn.Sigmoid()
        )

        self.conv = nn.Conv2d(1, 1, kernel_size=1)

    def forward(self, x):
        # b, c, _, _ = x.size()
        gp = self.avg_pool(x)
        se = self.fc(gp)
        out1 = x*se

        input2=out1
        mean = torch.mean(out1, dim=1, keepdim=True)
        mc = self.conv(mean)
        out2 = mc * input2

        # out = out2 + x
        return out2

class TripletAttention(nn.Module):
    def __init__(self,in_channel,ratio=2,no_spatial=False):
        super(TripletAttention,self).__init__()
        self.cw = AttentionGate()
        self.hc = AttentionGate()
        self.no_spatial=no_spatial

        self.csc = CSCLayer(in_channel)
        self.bn = nn.BatchNorm2d(in_channel)
        self.relu = nn.LeakyReLU()


    def forward(self, x):
        # cw融合
        # 1.经过旋转
        x_perm1 = x.permute(0,2,1,3).contiguous()
        # 2.Z-Pool + BN + sigmoid
        x_out1 = self.cw(x_perm1)
        # 3.转回来
        x_out11 = x_out1.permute(0,2,1,3).contiguous()
        x_perm2 = x.permute(0,3,2,1).contiguous()
        x_out2 = self.hc(x_perm2)
        x_out21 = x_out2.permute(0,3,2,1).contiguous()

        x_out = self.csc(x)
        x_out = 1/3 * (x_out + x_out11 + x_out21)
        return x_out




if __name__ == '__main__':
    SA = TripletAttention(64)
    data_in = torch.randn(2,64,522,522)
    data_out = SA(data_in)
    print(data_in.shape)  # torch.Size([8, 32, 300, 300])
    print(data_out.shape)  # torch.Size([8, 1, 300, 300])
    # summary(SA, input_size=(64,522,522))