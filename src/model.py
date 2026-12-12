"""RF-SpectroNet (class name ``BasicCNN``): the network trained by ``src/Main.py``.

The layer definitions are identical to those in ``Main.py``; they live here so the
model can be imported (by the Colab notebook and ``app.py``) without starting a
training run. 86,196 trainable parameters for 12 classes.
"""
import torch
import torch.nn as nn

# ImageFolder sorts class folders by name, so this is the label order of the
# trained model (index -> class).
CLASS_NAMES = ['16-QAM', 'B-FM', 'BPSK', 'Barker', 'CPFSK', 'DSB-AM',
               'GFSK', 'LFM', 'PAM4', 'QPSK', 'Rect', 'StepFM']
RADAR_CLASSES = {'Barker', 'LFM', 'Rect', 'StepFM'}
IMAGE_SIZE = 224
MEAN = STD = (0.5, 0.5, 0.5)


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021)."""

    def __init__(self, inp, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU()
        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.last_maps = None  # (a_h, a_w) of the last forward pass, for visualisation

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        if not torch.jit.is_tracing():
            self.last_maps = (a_h.detach(), a_w.detach())
        return identity * a_w * a_h


class MBConvCA(nn.Module):
    """Inverted residual block (MobileNetV2) with Coordinate Attention."""

    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.use_res_connect = stride == 1 and inp == oup
        hidden_dim = int(round(inp * expand_ratio))
        layers = []
        if expand_ratio != 1:
            layers.extend([nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                           nn.BatchNorm2d(hidden_dim), nn.SiLU(inplace=True)])
        layers.extend([nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                       nn.BatchNorm2d(hidden_dim), nn.SiLU(inplace=True)])
        self.conv = nn.Sequential(*layers)
        self.ca = CoordAtt(hidden_dim)
        self.project = nn.Sequential(nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                                     nn.BatchNorm2d(oup))

    def forward(self, x):
        out = self.project(self.ca(self.conv(x)))
        return x + out if self.use_res_connect else out


class BasicCNN(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        self.blocks = nn.Sequential(
            MBConvCA(16, 24, stride=2, expand_ratio=2),
            MBConvCA(24, 40, stride=2, expand_ratio=2),
            MBConvCA(40, 64, stride=2, expand_ratio=2),
            MBConvCA(64, 80, stride=2, expand_ratio=2),
            MBConvCA(80, 128, stride=1, expand_ratio=2),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        x = x.view(x.size(0), -1)
        return self.fc(self.dropout(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = BasicCNN(len(CLASS_NAMES))
    print(f"Trainable parameters: {count_parameters(m):,}")
