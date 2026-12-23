import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(ConvBNReLU, self).__init__()
        padding = ((kernel_size - 1) // 2)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class ResidualRefineBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualRefineBlock, self).__init__()
        self.conv1 = ConvBNReLU(in_channels, out_channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return self.relu(out + identity)


class ResNetEncoder(nn.Module):
    """
    ImageNet-style ResNet encoder used in a weight-shared Siamese manner.

    Returned feature scales:
        f1: 1/2 resolution,  stem channels
        f2: 1/4 resolution,  layer1 channels
        f3: 1/8 resolution,  layer2 channels
        f4: 1/16 resolution, layer3 channels

    The original ResNet layer4 is removed. This keeps a higher-resolution
    deepest feature map, which is useful for dense change localization.
    """

    def __init__(self, in_channels=3, backbone="resnet18", pretrained=False):
        super(ResNetEncoder, self).__init__()
        if backbone not in ["resnet18", "resnet34", "resnet50"]:
            raise NotImplementedError("Supported backbones: resnet18, resnet34, resnet50.")
        if pretrained and in_channels != 3:
            raise ValueError("ImageNet-pretrained ResNet backbones require in_channels=3.")

        net = self._build_torchvision_resnet(backbone, pretrained)
        self.backbone = backbone
        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3

        if backbone in ["resnet18", "resnet34"]:
            self.out_channels = [64, 64, 128, 256]
        else:
            self.out_channels = [64, 256, 512, 1024]

    def _build_torchvision_resnet(self, backbone, pretrained):
        try:
            from torchvision.models import (
                ResNet18_Weights,
                ResNet34_Weights,
                ResNet50_Weights,
                resnet18,
                resnet34,
                resnet50)

            builders = {
                "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1),
                "resnet34": (resnet34, ResNet34_Weights.IMAGENET1K_V1),
                "resnet50": (resnet50, ResNet50_Weights.IMAGENET1K_V2)}

            builder, default_weights = builders[backbone]
            return builder(weights=default_weights if pretrained else None)
        except ImportError as exc:
            raise ImportError("Please install torchvision to use ResNet backbones.") from exc
        except Exception:
            from torchvision.models import resnet18, resnet34, resnet50

            builders = {"resnet18": resnet18,
                        "resnet34": resnet34,
                        "resnet50": resnet50}
            return builders[backbone](pretrained=pretrained)

    def forward(self, x):
        f1 = self.relu(self.bn1(self.conv1(x)))
        # f2 = self.layer1(self.maxpool(f1))
        f2 = self.layer1(f1)
        f3 = self.layer2(f2)
        f4 = self.layer3(f3)
        return f1, f2, f3, f4


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x):
        avg_att = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_att = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg_att + max_att)


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        att = torch.cat([avg_map, max_map], dim=1)
        return torch.sigmoid(self.conv(att))


class ChangeAttention(nn.Module):
    def __init__(self, channels):
        super(ChangeAttention, self).__init__()
        self.channel_att = ChannelAttention(channels)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x


class TemporalDifferenceEnhancement(nn.Module):
    """Fuse dual-temporal features into a change-sensitive representation."""

    def __init__(self, channels):
        super(TemporalDifferenceEnhancement, self).__init__()
        self.fuse = nn.Sequential(
            ConvBNReLU(channels * 5, channels),
            ResidualRefineBlock(channels, channels),
        )
        self.diff_proj = ConvBNReLU(channels, channels, kernel_size=1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )
        self.attention = ChangeAttention(channels)

    def forward(self, feat_a, feat_b):
        abs_diff = torch.abs(feat_a - feat_b)
        signed_diff = feat_b - feat_a
        interaction = feat_a * feat_b
        fusion = torch.cat([feat_a, feat_b, abs_diff, signed_diff, interaction], dim=1)
        fusion = self.fuse(fusion)
        gate = self.gate(torch.cat([fusion, abs_diff], dim=1))
        enhanced = fusion + gate * self.diff_proj(abs_diff)
        return self.attention(enhanced)


class _DivergenceMaskGenerator(nn.Module):
    def __init__(self, hidden_channels=8):
        super(_DivergenceMaskGenerator, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True))

    def forward(self, x):
        return self.net(x)

class SSIMFusion(nn.Module):
    def __init__(self, in_channels, window_size=5, eps=1e-8, c1=1e-8, c2=9e-8):
        super(SSIMFusion, self).__init__()

        out_channels = in_channels

        self.out_channels = out_channels
        self.window_size = window_size
        self.padding = window_size // 2
        self.eps = eps
        self.c1 = c1
        self.c2 = c2

        self.change_fuse = nn.Sequential(
            ConvBNReLU(out_channels * 3, out_channels),
            ChangeAttention(out_channels))

    def _local_avg(self, x):
        return F.avg_pool2d(x, kernel_size=self.window_size, stride=1, padding=self.padding)

    def _ssim_dissimilarity(self, feat_a, feat_b):
        mu_a = self._local_avg(feat_a)
        mu_b = self._local_avg(feat_b)

        sigma_a = self._local_avg(feat_a * feat_a) - mu_a * mu_a
        sigma_b = self._local_avg(feat_b * feat_b) - mu_b * mu_b
        sigma_ab = self._local_avg(feat_a * feat_b) - mu_a * mu_b

        numerator = (2.0 * mu_a * mu_b + self.c1) * (2.0 * sigma_ab + self.c2)
        denominator = (mu_a * mu_a + mu_b * mu_b + self.c1) * (sigma_a + sigma_b + self.c2)
        ssim = numerator / denominator.clamp_min(self.eps)

        dissimilarity = (1.0 - ssim)
        return dissimilarity

    def forward(self, feat_a, feat_b, return_aux=None):
        struct_diff = self._ssim_dissimilarity(feat_a, feat_b)

        abs_diff = torch.abs(feat_a - feat_b)
        struct_aware_diff = abs_diff * struct_diff
        change_feat = self.change_fuse(torch.cat([feat_a, feat_b, struct_aware_diff], dim=1))

        return change_feat


class DifferenceGuidedAttentionFusion(nn.Module):
    """Change fusion guided by difference-aware channel and spatial attention."""

    def __init__(self, in_channels, reduction=16):
        super(DifferenceGuidedAttentionFusion, self).__init__()
        hidden_channels = max(in_channels // reduction, 4)

        self.channel_gate = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid())
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid())
        self.diff_refine = nn.Sequential(
            ConvBNReLU(in_channels, in_channels),
            ResidualRefineBlock(in_channels, in_channels))
        self.fuse = nn.Sequential(
            ConvBNReLU(in_channels * 4, in_channels),
            ResidualRefineBlock(in_channels, in_channels),
            ChangeAttention(in_channels))

    def forward(self, feat_a, feat_b):
        abs_diff = torch.abs(feat_a - feat_b)

        avg_pool = F.adaptive_avg_pool2d(abs_diff, 1)
        max_pool = F.adaptive_max_pool2d(abs_diff, 1)
        channel_att = self.channel_gate(avg_pool + max_pool)

        avg_map = torch.mean(abs_diff, dim=1, keepdim=True)
        max_map, _ = torch.max(abs_diff, dim=1, keepdim=True)
        spatial_att = self.spatial_gate(torch.cat([avg_map, max_map], dim=1))

        enhanced_diff = abs_diff * (channel_att) * (spatial_att)
        enhanced_diff = self.diff_refine(enhanced_diff)
        return self.fuse(torch.cat([feat_a, feat_b, abs_diff, enhanced_diff], dim=1))


class CVASAMFusion(nn.Module):
    """
    Fuse dual-temporal features with a compact CVA/SAM-guided change prior.

    CVA measures relative change magnitude, while SAM measures feature-vector
    direction change. They only produce a one-channel prior map, keeping the
    main fusion branch focused on the absolute temporal difference.
    """

    def __init__(self, in_channels, prior_hidden_channels=8, eps=1e-6):
        super(CVASAMFusion, self).__init__()
        self.eps = eps
        self.prior_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            # nn.Conv2d(prior_hidden_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid())
        self.diff_fuse = nn.Sequential(ConvBNReLU(in_channels, in_channels))
                                       # ResidualRefineBlock(in_channels, in_channels),
                                       # ChangeAttention(in_channels))

    def _change_vector_analysis(self, feat_a, feat_b):
        diff = feat_b - feat_a
        cva = torch.sqrt(torch.sum(diff * diff, dim=1, keepdim=True) + self.eps)
        norm_a = torch.sqrt(torch.sum(feat_a * feat_a, dim=1, keepdim=True) + self.eps)
        norm_b = torch.sqrt(torch.sum(feat_b * feat_b, dim=1, keepdim=True) + self.eps)
        return cva / (norm_a + norm_b + self.eps)

    def _spectral_angle_mapper(self, feat_a, feat_b):
        dot = torch.sum(feat_a * feat_b, dim=1, keepdim=True)
        norm_a = torch.sqrt(torch.sum(feat_a * feat_a, dim=1, keepdim=True) + self.eps)
        norm_b = torch.sqrt(torch.sum(feat_b * feat_b, dim=1, keepdim=True) + self.eps)
        cos = dot / (norm_a * norm_b).clamp_min(self.eps)
        angle = torch.acos(cos.clamp(-1.0 + self.eps, 1.0 - self.eps))
        return angle / math.pi

    def forward(self, feat_a, feat_b):
        abs_diff = torch.abs(feat_a - feat_b)
        cva = self._change_vector_analysis(feat_a, feat_b)
        sam = self._spectral_angle_mapper(feat_a, feat_b)
        change_prior = self.prior_gate(torch.cat([cva, sam], dim=1))
        return self.diff_fuse(abs_diff * (1.0 + change_prior))


class MultiScaleContext(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleContext, self).__init__()
        branch_channels = out_channels // 4
        self.branch1 = ConvBNReLU(in_channels, branch_channels, kernel_size=1)
        self.branch2 = ConvBNReLU(in_channels, branch_channels, dilation=2)
        self.branch3 = ConvBNReLU(in_channels, branch_channels, dilation=4)
        self.branch4 = ConvBNReLU(in_channels, branch_channels, dilation=6)
        self.project = nn.Sequential(
            ConvBNReLU(branch_channels * 4, out_channels, kernel_size=1),
            ChangeAttention(out_channels))

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)
        return self.project(torch.cat([x1, x2, x3, x4], dim=1))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()
        self.skip_refine = nn.Sequential(
            ConvBNReLU(skip_channels, skip_channels),
            ChangeAttention(skip_channels))
        self.decode = nn.Sequential(
            ConvBNReLU(in_channels + skip_channels, out_channels),
            ResidualRefineBlock(out_channels, out_channels))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.skip_refine(skip)
        x = torch.cat([x, skip], dim=1)
        return self.decode(x)


class SegmentationHead(nn.Module):
    def __init__(self, in_channels):
        super(SegmentationHead, self).__init__()
        self.pred = nn.Sequential(
            ConvBNReLU(in_channels, in_channels),
            nn.Conv2d(in_channels, 1, kernel_size=1))

    def forward(self, x, output_size):
        x = self.pred(x)
        if x.shape[-2:] != output_size:
            x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return x


class ImageLevelHead(nn.Module):
    def __init__(self, in_channels):
        super(ImageLevelHead, self).__init__()

        # self.classifier = nn.Sequential(
        #     nn.Linear(in_channels, 1),
        #     nn.ReLU(inplace=True))
        self.classifier = nn.Linear(in_channels, 1)

    def forward(self, x):
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        avg_pool = avg_pool.flatten(1)
        output = self.classifier(avg_pool)
        output = output.squeeze(1)

        return output


class Net(nn.Module):
    def __init__(self, in_channels=3, backbone="resnet18", pretrained=True):
        super(Net, self).__init__()
        self.encoder = ResNetEncoder(in_channels=in_channels, backbone=backbone, pretrained=pretrained)
        res_channels = self.encoder.out_channels
        decoder_channels = res_channels

        self.diff1 = SSIMFusion(res_channels[0])
        self.diff2 = SSIMFusion(res_channels[1])
        self.diff3 = SSIMFusion(res_channels[2])
        self.diff4 = SSIMFusion(res_channels[3])

        self.cls_head = ImageLevelHead(decoder_channels[3])

        self.dec3 = DecoderBlock(decoder_channels[3], res_channels[2], decoder_channels[2])
        self.dec2 = DecoderBlock(decoder_channels[2], res_channels[1], decoder_channels[1])
        self.dec1 = DecoderBlock(decoder_channels[1], res_channels[0], decoder_channels[0])

        self.seg_head = SegmentationHead(decoder_channels[0])

    def forward(self, imageA, imageB):
        output_size = imageA.shape[-2:]

        featA = self.encoder(imageA)
        featB = self.encoder(imageB)

        change4 = self.diff4(featA[3], featB[3])
        change3 = self.diff3(featA[2], featB[2])
        change2 = self.diff2(featA[1], featB[1])
        change1 = self.diff1(featA[0], featB[0])

        cls_logits = self.cls_head(change4)

        dec3 = self.dec3(change4, change3)
        dec2 = self.dec2(dec3, change2)
        dec1 = self.dec1(dec2, change1)

        seg_logits = self.seg_head(dec1, output_size)


        return {"seg_logits": seg_logits,
                "cls_logits": cls_logits}



