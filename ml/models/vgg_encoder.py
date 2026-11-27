
import torch
import torch.nn as nn
import torch.nn.functional as F


class VGG16P2M(nn.Module):
    """
    Custom VGG-style image encoder used by Pixel2Mesh.

    Input:
        (B, 3, 224, 224)

    Output:
        Four image feature maps:
        (B, 64, 56, 56)
        (B, 128, 28, 28)
        (B, 256, 14, 14)
        (B, 512, 7, 7)
    """

    def __init__(self, n_classes_input=3):
        super().__init__()

        self.features_dim = 960

        # Initial feature extraction
        self.conv0_1 = nn.Conv2d(
            n_classes_input, 16, 3, stride=1, padding=1
        )
        self.conv0_2 = nn.Conv2d(
            16, 16, 3, stride=1, padding=1
        )

        # 224 -> 112
        self.conv1_1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv1_2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv1_3 = nn.Conv2d(32, 32, 3, padding=1)

        # 112 -> 56
        self.conv2_1 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.conv2_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv2_3 = nn.Conv2d(64, 64, 3, padding=1)

        # 56 -> 28
        self.conv3_1 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv3_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv3_3 = nn.Conv2d(128, 128, 3, padding=1)

        # 28 -> 14
        self.conv4_1 = nn.Conv2d(128, 256, 5, stride=2, padding=2)
        self.conv4_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv4_3 = nn.Conv2d(256, 256, 3, padding=1)

        # 14 -> 7
        self.conv5_1 = nn.Conv2d(256, 512, 5, stride=2, padding=2)
        self.conv5_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv5_4 = nn.Conv2d(512, 512, 3, padding=1)

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, img):

        if img.ndim != 4 or img.shape[1] != 3:
            raise ValueError(
                "Expected image tensor with shape (B, 3, H, W)"
            )

        # Initial block
        x = F.relu(self.conv0_1(img))
        x = F.relu(self.conv0_2(x))

        # Block 1
        x = F.relu(self.conv1_1(x))
        x = F.relu(self.conv1_2(x))
        x = F.relu(self.conv1_3(x))

        # Block 2
        x = F.relu(self.conv2_1(x))
        x = F.relu(self.conv2_2(x))
        x = F.relu(self.conv2_3(x))
        img2 = x

        # Block 3
        x = F.relu(self.conv3_1(x))
        x = F.relu(self.conv3_2(x))
        x = F.relu(self.conv3_3(x))
        img3 = x

        # Block 4
        x = F.relu(self.conv4_1(x))
        x = F.relu(self.conv4_2(x))
        x = F.relu(self.conv4_3(x))
        img4 = x

        # Block 5
        x = F.relu(self.conv5_1(x))
        x = F.relu(self.conv5_2(x))
        x = F.relu(self.conv5_3(x))
        x = F.relu(self.conv5_4(x))
        img5 = x

        return [img2, img3, img4, img5]


class VGG16PretrainedP2M(nn.Module):
    """
    ImageNet-pretrained torchvision VGG16 backbone with 1x1 adapters
    producing the exact [64, 128, 256, 512] feature maps at
    56x56, 28x28, 14x14, and 7x7 expected by Pixel2Mesh (960 channels).
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        features = vgg16(weights=weights).features

        # VGG16 feature slices verified on (B, 3, 224, 224):
        # :16 -> (B, 256, 56, 56), 16:23 -> (B, 512, 28, 28),
        # 23:30 -> (B, 512, 14, 14), 30:31 -> (B, 512, 7, 7)
        self.block_56 = nn.Sequential(*list(features[:16]))
        self.block_28 = nn.Sequential(*list(features[16:23]))
        self.block_14 = nn.Sequential(*list(features[23:30]))
        self.block_7 = nn.Sequential(*list(features[30:31]))

        self.adapter_56 = nn.Conv2d(256, 64, kernel_size=1)
        self.adapter_28 = nn.Conv2d(512, 128, kernel_size=1)
        self.adapter_14 = nn.Conv2d(512, 256, kernel_size=1)
        self.adapter_7 = nn.Conv2d(512, 512, kernel_size=1)

        self.features_dim = 960
        self._init_adapters()

    def _init_adapters(self):
        for m in (self.adapter_56, self.adapter_28, self.adapter_14, self.adapter_7):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def backbone_parameters(self):
        for block in (self.block_56, self.block_28, self.block_14, self.block_7):
            yield from block.parameters()

    def adapter_parameters(self):
        for adapter in (self.adapter_56, self.adapter_28, self.adapter_14, self.adapter_7):
            yield from adapter.parameters()

    def freeze_backbone(self):
        for p in self.backbone_parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone_parameters():
            p.requires_grad = True

    def forward(self, img):
        if img.ndim != 4 or img.shape[1] != 3:
            raise ValueError("Expected image tensor with shape (B, 3, H, W)")

        f56 = self.block_56(img)
        f28 = self.block_28(f56)
        f14 = self.block_14(f28)
        f7 = self.block_7(f14)

        return [
            self.adapter_56(f56),
            self.adapter_28(f28),
            self.adapter_14(f14),
            self.adapter_7(f7),
        ]
