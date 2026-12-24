"""U-Net family for the ablation (Ronneberger et al., 2015; residual blocks after He et al., 2016 / Zhang et al.,
2018; additive attention gates after Oktay et al., 2018). Four down-sampling stages, base width 32
(32-64-128-256, bottleneck 512), batch normalisation, transposed-convolution up-sampling, 1 x 1 output convolution.

Block types
  plain    : (conv3x3-BN-ReLU) x 2
  residual : conv3x3-BN-ReLU-conv3x3-BN + projection shortcut (1x1 conv-BN when channels change), then ReLU
Attention gate (on each skip connection): x' = x * sigmoid(psi(ReLU(W_x x + W_g g))), with g the decoder feature
  before up-sampling (resampled to the skip resolution), inter-channels = skip channels / 2.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Plain(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                               nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.f(x)


class Residual(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                               nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o))
        self.p = nn.Identity() if i == o else nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.f(x) + self.p(x))


class Gate(nn.Module):
    def __init__(self, cx, cg):
        super().__init__()
        ci = max(cx // 2, 1)
        self.wx = nn.Sequential(nn.Conv2d(cx, ci, 1, bias=False), nn.BatchNorm2d(ci))
        self.wg = nn.Sequential(nn.Conv2d(cg, ci, 1, bias=True), nn.BatchNorm2d(ci))
        self.psi = nn.Sequential(nn.Conv2d(ci, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.last = None

    def forward(self, x, g):
        g = F.interpolate(self.wg(g), size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = self.psi(F.relu(self.wx(x) + g)); self.last = a
        return x * a


class UNetFamily(nn.Module):
    def __init__(self, res_enc=False, res_dec=False, attn=False, base=32, **_):
        super().__init__()
        E = Residual if res_enc else Plain; Dc = Residual if res_dec else Plain
        ch = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([E(3, ch[0])] + [E(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([Dc(2 * ch[i], ch[i]) for i in range(4)])
        self.gates = nn.ModuleList([Gate(ch[i], ch[i + 1]) for i in range(4)]) if attn else None
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for i in reversed(range(4)):
            s = skips[i]
            if self.gates is not None:
                s = self.gates[i](s, x)
            x = self.dec[i](torch.cat([s, self.up[i](x)], 1))
        return self.out(x)
