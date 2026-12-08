"""Benchmark model zoo: one PyTorch definition per model, shared by every converter.

Every framework is fed the same nn.Module with the same weights:
  - torchvision models load their pretrained ImageNet weights;
  - the two imaging models use a fixed seed plus a data-dependent init so that
    activations stay inside the FP16 range (GPU backends run half precision).

MODELS maps a model name to (factory, input shape NCHW).
"""
import torch
import torch.nn as nn
import torchvision


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
        )


class UNet16(nn.Module):
    """4-level U-Net, base width 16: 3x3 convs, max-pool, 2x2 transposed conv, concat."""

    def __init__(self, cin=3, cout=2, base=16):
        super().__init__()
        b = base
        self.enc1, self.enc2 = ConvBlock(cin, b), ConvBlock(b, 2 * b)
        self.enc3, self.enc4 = ConvBlock(2 * b, 4 * b), ConvBlock(4 * b, 8 * b)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2)
        self.dec3 = ConvBlock(8 * b, 4 * b)
        self.up2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2)
        self.dec2 = ConvBlock(4 * b, 2 * b)
        self.up1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2)
        self.dec1 = ConvBlock(2 * b, b)
        self.head = nn.Conv2d(b, cout, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(e4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(torch.relu(self.c1(x)))


class SRx2(nn.Module):
    """Low-channel, full-resolution super-resolution net: 3x3 convs, residuals, PixelShuffle x2."""

    def __init__(self, c=16, blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])
        self.tail = nn.Conv2d(c, 12, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        x = self.stem(x)
        x = x + self.body(x)
        return self.shuffle(self.tail(x))


def _data_dependent_init(model, x, seed):
    """Rescale each conv so its output has unit std on x (keeps activations FP16-safe)."""
    torch.manual_seed(seed)
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    convs = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    model.eval()
    with torch.no_grad():
        for m in convs:
            stat = {}

            def record(mod, inputs, output, stat=stat):
                stat["std"] = output.std().item()

            h = m.register_forward_hook(record)
            model(x)
            h.remove()
            m.weight.div_(max(stat["std"], 1e-8))
    return model


def make_input(shape, seed=1234):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g)


def _tv(name, weights):
    return lambda: getattr(torchvision.models, name)(weights=weights).eval()


def _custom(cls, shape, seed):
    return lambda: _data_dependent_init(cls(), make_input(shape), seed).eval()


MODELS = {
    "mobilenet_v2": (_tv("mobilenet_v2", "IMAGENET1K_V2"), (1, 3, 224, 224)),
    "mobilenet_v3_large": (_tv("mobilenet_v3_large", "IMAGENET1K_V2"), (1, 3, 224, 224)),
    "resnet50": (_tv("resnet50", "IMAGENET1K_V2"), (1, 3, 224, 224)),
    "unet16_512": (_custom(UNet16, (1, 3, 512, 512), 7), (1, 3, 512, 512)),
    "srx2_360p": (_custom(SRx2, (1, 3, 360, 640), 11), (1, 3, 360, 640)),
}


def build(name):
    factory, shape = MODELS[name]
    return factory(), shape


_ARCH = {"unet16_512": UNet16, "srx2_360p": SRx2}


def build_from_state(name, state_path):
    """Rebuild a model from the weights saved by export_base.py (no download, no re-init).

    Used by the ExecuTorch and LiteRT exporters so that every framework converts
    bit-identical weights even when torch/torchvision versions differ between environments.
    """
    _, shape = MODELS[name]
    model = _ARCH[name]() if name in _ARCH else getattr(torchvision.models, name)(weights=None)
    model.load_state_dict(torch.load(state_path, map_location="cpu"))
    return model.eval(), shape
