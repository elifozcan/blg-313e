import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0


def sobel_magnitude(x):
    """(B,C,H,W) -> kanal başına Sobel gradyan büyüklüğü."""
    C = x.shape[1]
    kx = _SOBEL_X.to(x).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(x, kx, padding=1, groups=C)
    gy = F.conv2d(x, ky, padding=1, groups=C)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)


def dice_bce_loss(logits, target, eps=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)
    return bce + dice.mean()


def load_dinov2(backbone="dinov2_vits14", weights_path=None, repo_dir=None):
    """DINOv2'yi torch.hub ile yükler.

    - Varsayılan: GitHub'dan kod + dl.fbaipublicfiles.com'dan ağırlık otomatik iner
      (~/.cache/torch/hub altında önbelleğe alınır; ilk çalıştırmada internet gerekir).
    - Çevrimdışı: repo_dir = yerel facebookresearch/dinov2 klonu, weights_path = yerel .pth
    """
    if repo_dir:
        vit = torch.hub.load(repo_dir, backbone, source="local", pretrained=weights_path is None)
    else:
        vit = torch.hub.load("facebookresearch/dinov2", backbone, trust_repo=True,
                             pretrained=weights_path is None)
    if weights_path:
        vit.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return vit


class DinoFeatures(nn.Module):
    """Dondurulmuş DINOv2 yama özellikleri (modaliteler 3 kanala çoğaltılır)."""

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, backbone="dinov2_vits14", input_size=224, layers=(5, 8, 11), weights_path=None, repo_dir=None):
        super().__init__()
        assert input_size % 14 == 0, "input_size 14'ün katı olmalı"
        self.input_size, self.layers, self.backbone_name = input_size, list(layers), backbone
        if backbone == "random_conv":
            warnings.warn("random_conv: DINOv2 DEĞİL, yalnızca smoke test için rastgele öznitelik çıkarıcı")
            g = torch.Generator().manual_seed(0)
            self.net = nn.Sequential(nn.Conv2d(3, 32, 14, stride=14), nn.GELU(), nn.Conv2d(32, 32, 1))
            for p in self.net.parameters():
                p.data = torch.randn(p.shape, generator=g) * 0.1
            self.vit = None
        else:
            self.vit = load_dinov2(backbone, weights_path, repo_dir)
            self.net = None
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1))

    def train(self, mode=True):
        return super().train(False)  # hep eval

    def forward(self, x):
        """x: (N,1,H,W) -> list[(N,D,h,w)]"""
        x = F.interpolate(x, size=(self.input_size,) * 2, mode="bilinear", align_corners=False)
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        if self.vit is None:
            return [self.net(x)]
        return list(self.vit.get_intermediate_layers(x, n=self.layers, reshape=True, norm=True))


class SobelDinoLoss(nn.Module):
    """Etiketsiz görev-farkındalıklı kayıp: Sobel kenar ağırlıklı DINOv2 özellik (1-cos) kaybı + küçük L1."""

    def __init__(self, backbone="dinov2_vits14", input_size=224, layers=(5, 8, 11), weights_path=None,
                 repo_dir=None, channels=(0, 1, 2, 3), feat_weight=1.0, pixel_weight=0.1, sobel_alpha=4.0):
        super().__init__()
        self.feat = DinoFeatures(backbone, input_size, layers, weights_path, repo_dir)
        self.channels, self.fw, self.pw, self.alpha = list(channels), feat_weight, pixel_weight, sobel_alpha

    @torch.no_grad()
    def _edge_weight(self, clean_ch):
        e = sobel_magnitude(clean_ch)
        e = e / (e.amax((-2, -1), keepdim=True) + 1e-8)  # [0,1]
        return 1.0 + self.alpha * e

    def forward(self, den, clean):
        d, c = den[:, self.channels], clean[:, self.channels]
        B, C, H, W = d.shape
        w = self._edge_weight(c).reshape(B * C, 1, H, W)
        w = F.interpolate(w, size=(self.feat.input_size,) * 2, mode="bilinear", align_corners=False)
        with torch.no_grad():
            fc = self.feat(c.reshape(B * C, 1, H, W))
        fd = self.feat(d.reshape(B * C, 1, H, W))
        loss = 0.0
        for a, b in zip(fd, fc):
            wl = F.adaptive_avg_pool2d(w, a.shape[-2:])
            dist = 1 - F.cosine_similarity(a, b, dim=1, eps=1e-6).unsqueeze(1)
            loss = loss + (wl * dist).sum() / wl.sum()
        feat_loss = loss / len(fd)
        pix = F.l1_loss(den, clean)
        total = self.fw * feat_loss + self.pw * pix
        return total, {"feat": feat_loss.item(), "l1": pix.item()}


class TaskAwareLoss(nn.Module):
    """Etiketli referans: L1 + dondurulmuş (temiz görüntüyle eğitilmiş) segmenterden Dice+BCE."""

    def __init__(self, segmenter, pixel_weight=1.0, seg_weight=0.1):
        super().__init__()
        self.seg = segmenter.eval()
        for p in self.seg.parameters():
            p.requires_grad_(False)
        self.pw, self.sw = pixel_weight, seg_weight

    def train(self, mode=True):
        super().train(mode)
        self.seg.eval()
        return self

    def forward(self, den, clean, label):
        pix = F.l1_loss(den, clean)
        seg = dice_bce_loss(self.seg(den), label)
        return self.pw * pix + self.sw * seg, {"l1": pix.item(), "seg": seg.item()}
