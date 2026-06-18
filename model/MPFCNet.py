import torch
from torch import nn
from model.SCMIAttention import TripletAttention
from torchsummary import summary

class CompositeBlock(nn.Module):
    def __init__(self, in_channel, out_channel,b=False,z=False):
        super(CompositeBlock, self).__init__()

        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1),
            # nn.BatchNorm2d(out_channel),
            # nn.Dropout2d(0.3),
            # nn.ReLU()
        )
        self.conv3x3_1 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )
        self.conv3x3_2 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )
        self.attention = TripletAttention(out_channel)


    def forward(self, x):
        w4 = self.conv1x1(x)
        w3 = self.conv3x3_1(w4) + w4
        w2 = self.conv3x3_2(w3)

        w = w4 + w2 + w3
        # if self.b:
        #     w = self.attention(w)
        output = self.attention(w)
        return output


class MPFCNet(nn.Module):
    def __init__(self,inch,outch):
        super(MPFCNet, self).__init__()

        self.conv1 = CompositeBlock(inch, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = CompositeBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = CompositeBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.conv4 = CompositeBlock(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        self.conv5 = CompositeBlock(512, 1024)
        self.up5_2 = nn.ConvTranspose2d(1024, 2, 16, stride=16)
        # self.up5_2 = nn.ConvTranspose2d(1024, 64, 16, stride=16)
        self.up6 = nn.ConvTranspose2d(1024, 512, 2, stride=2)

        self.conv6 = CompositeBlock(1024, 512)
        self.up6_2 = nn.ConvTranspose2d(512, 6, 8, stride=8)
        # self.up6_2 = nn.ConvTranspose2d(512, 64, 8, stride=8)
        self.up7 = nn.ConvTranspose2d(512, 256, 2, stride=2)

        self.conv7 = CompositeBlock(512, 256)
        self.up7_2 = nn.ConvTranspose2d(256, 8, 4, stride=4)
        # self.up7_2 = nn.ConvTranspose2d(256, 64, 4, stride=4)
        self.up8 = nn.ConvTranspose2d(256, 128, 2, stride=2)

        self.conv8 = CompositeBlock(256, 128)
        self.up8_2 = nn.ConvTranspose2d(128, 16, 2, stride=2)
        self.up9 = nn.ConvTranspose2d(128, 64, 2, stride=2)

        self.conv9 = CompositeBlock(128, 64)

        self.conv10 = nn.Conv2d(64, outch, 1)


        self.ch1 = nn.Conv2d(256,1024,padding=0,kernel_size=2,stride=2)
        self.ch2 = nn.Conv2d(128, 512, padding=0, kernel_size=2, stride=2)
        self.ch3 = nn.Conv2d(64, 256, padding=0, kernel_size=2, stride=2)

        self.upf4 = nn.ConvTranspose2d(512, 512, 2, stride=2)
        self.convd4 = nn.Sequential(
            nn.Conv2d(1024, 512, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        self.upf3 = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.convd3 = nn.Sequential(
            nn.Conv2d(512, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.upf2 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.convd2 = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.upf1 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.convd1 = nn.Sequential(
            nn.Conv2d(128, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )



    def forward(self,x):
        e1=self.conv1(x)
        p1=self.pool1(e1)
        e2=self.conv2(p1)
        p2=self.pool2(e2)
        e3=self.conv3(p2)
        p3=self.pool3(e3)
        e4=self.conv4(p3)
        c1=self.pool4(e4)
        c2=self.conv5(c1)

        f4 = self.conv6(c2)
        d4 = torch.cat([self.upf4(f4), e4], dim=1) + self.ch1(e3)
        d4 = self.convd4(d4)


        f3 = self.conv7(d4)
        d3 = torch.cat([self.upf3(f3), e3], dim=1) + self.ch2(e2)
        d3 = self.convd3(d3)

        f2 = self.conv8(d3)
        d2 = torch.cat([self.upf2(f2), e2], dim=1) + self.ch3(e1)
        d2 = self.convd2(d2)

        f1 = self.conv9(d2)
        d1 = torch.cat([self.upf1(f1), e1], dim=1)
        d1 = self.convd1(d1)

        up5_2 = self.up5_2(c2)

        up6_2 = self.up6_2(d4)

        up7_2 = self.up7_2(d3)

        up8_2 = self.up8_2(d2)

        out = torch.cat([up5_2,up6_2,up7_2,up8_2,d1],dim=1)

        c10=self.conv10(out)
        #out = nn.Sigmoid()(c10)
        return c10

        # return {"out": c10}
if __name__ == '__main__':
    model = MPFCNet(3,1)
    input = torch.rand(1,3,224,224)
    output = model(input)
    print(output.shape)


    summary(model, (3, 224, 224), device='cpu')








