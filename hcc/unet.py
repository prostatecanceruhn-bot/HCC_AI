import torch
import torch.nn as nn
import torch.nn.functional as F

# --------- basic blocks ---------

class DoubleConv(nn.Module):
    """(Conv => BN => ReLU) x2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """Downscale with maxpool then DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upscale then concat skip, then DoubleConv.
       in_ch: decoder input channels
       skip_ch: channels in fused skip feature
       out_ch: output channels of this stage
    """
    def __init__(self, in_ch, skip_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.reduce = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        else:
            self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
            self.reduce = nn.Identity()

        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = self.reduce(x)

        # handle small mismatches in H/W
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                          diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

# --------- gated fusion block ---------

class GatedFusion(nn.Module):
    """
    Gated fusion of two feature maps with same #channels: F1, F2 (B, C, H, W)
    gate = sigmoid(Conv1x1([F1,F2]))  # per-channel gate
    out  = gate * F1 + (1 - gate) * F2
    """
    def __init__(self, channels):
        super().__init__()
        self.gate_conv = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=True)

    def forward(self, f1, f2):
        # concatenate along channels
        x = torch.cat([f1, f2], dim=1)  # (B, 2C, H, W)
        gate = torch.sigmoid(self.gate_conv(x))  # (B, C, H, W)
        out = gate * f1 + (1.0 - gate) * f2
        return out

# --------- Dual-Encoder / Single-Decoder U-Net with gated fusion ---------

class DualUNetGated(nn.Module):
    """
    Two input branches (encoders), gated fusion at each scale, single decoder.

    Args:
        in_ch1: RGB, edge and grayscale intensity (3 + 1 + 1 channels)
        in_ch2: RGB and auxiliary mask (3 + 1 channels)
        num_classes: output channels (1 for binary, K for multi-class)
        base_ch: base width (64 is standard)
        bilinear: use bilinear upsample or transposed conv in decoder
    """
    def __init__(self, in_ch1=5, in_ch2=4, num_classes=1, base_ch=16, bilinear=True):
        super().__init__()

        # Encoder 1
        self.enc1_0 = DoubleConv(in_ch1, base_ch)
        self.enc1_1 = Down(base_ch, base_ch * 2)
        self.enc1_2 = Down(base_ch * 2, base_ch * 4)
        self.enc1_3 = Down(base_ch * 4, base_ch * 8)
        self.enc1_4 = Down(base_ch * 8, base_ch * 16)

        # Encoder 2
        self.enc2_0 = DoubleConv(in_ch2, base_ch)
        self.enc2_1 = Down(base_ch, base_ch * 2)
        self.enc2_2 = Down(base_ch * 2, base_ch * 4)
        self.enc2_3 = Down(base_ch * 4, base_ch * 8)
        self.enc2_4 = Down(base_ch * 8, base_ch * 16)

        # Gated fusion at each scale
        self.gate0 = GatedFusion(base_ch)
        self.gate1 = GatedFusion(base_ch * 2)
        self.gate2 = GatedFusion(base_ch * 4)
        self.gate3 = GatedFusion(base_ch * 8)
        self.gate4 = GatedFusion(base_ch * 16)  # bottleneck

        # Decoder uses fused features as skips
        self.up1 = Up(in_ch=base_ch * 16, skip_ch=base_ch * 8, out_ch=base_ch * 8, bilinear=bilinear)
        self.up2 = Up(in_ch=base_ch * 8,  skip_ch=base_ch * 4, out_ch=base_ch * 4, bilinear=bilinear)
        self.up3 = Up(in_ch=base_ch * 4,  skip_ch=base_ch * 2, out_ch=base_ch * 2, bilinear=bilinear)
        self.up4 = Up(in_ch=base_ch * 2,  skip_ch=base_ch,     out_ch=base_ch,     bilinear=bilinear)

        self.outc = OutConv(base_ch, num_classes)
        self.sigmoid = nn.Sigmoid()
        

    def forward(self, x1, x2):
        # ----- encoder branch 1 -----
        e10 = self.enc1_0(x1)      # C
        e11 = self.enc1_1(e10)     # 2C
        e12 = self.enc1_2(e11)     # 4C
        e13 = self.enc1_3(e12)     # 8C
        e14 = self.enc1_4(e13)     # 16C

        # ----- encoder branch 2 -----
        e20 = self.enc2_0(x2)      # C
        e21 = self.enc2_1(e20)     # 2C
        e22 = self.enc2_2(e21)     # 4C
        e23 = self.enc2_3(e22)     # 8C
        e24 = self.enc2_4(e23)     # 16C

        # ----- gated fusion at each scale -----
        f0 = self.gate0(e10, e20)  # C
        f1 = self.gate1(e11, e21)  # 2C
        f2 = self.gate2(e12, e22)  # 4C
        f3 = self.gate3(e13, e23)  # 8C
        f4 = self.gate4(e14, e24)  # 16C  (bottleneck)

        # ----- decoder with fused skips -----
        x = self.up1(f4, f3)   # → 8C
        x = self.up2(x,  f2)   # → 4C
        x = self.up3(x,  f1)   # → 2C
        x = self.up4(x,  f0)   # → C

        logits = self.outc(x)  # (B, num_classes, H, W)
        outputs = self.sigmoid(logits)
        return outputs, logits

