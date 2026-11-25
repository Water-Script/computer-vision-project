from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1, bias = False),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace = True),
            nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1, bias = False),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace = True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 4, base_channels: int = 32) -> None:
        super().__init__()
        channels = [base_channels * (2 ** index) for index in range(5)]

        self.encoder1 = ConvBlock(in_channels, channels[0])
        self.encoder2 = ConvBlock(channels[0], channels[1])
        self.encoder3 = ConvBlock(channels[1], channels[2])
        self.encoder4 = ConvBlock(channels[2], channels[3])
        self.bottleneck = ConvBlock(channels[3], channels[4])
        self.pool = nn.MaxPool2d(kernel_size = 2)

        self.up4 = nn.Conv2d(channels[4], channels[3], kernel_size = 1)
        self.decoder4 = ConvBlock(channels[4], channels[3])
        self.up3 = nn.Conv2d(channels[3], channels[2], kernel_size = 1)
        self.decoder3 = ConvBlock(channels[3], channels[2])
        self.up2 = nn.Conv2d(channels[2], channels[1], kernel_size = 1)
        self.decoder2 = ConvBlock(channels[2], channels[1])
        self.up1 = nn.Conv2d(channels[1], channels[0], kernel_size = 1)
        self.decoder1 = ConvBlock(channels[1], channels[0])
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size = 1)

    @staticmethod
    def _upsample(inputs: torch.Tensor, skip: torch.Tensor, projection: nn.Module) -> torch.Tensor:
        inputs = functional.interpolate(inputs, size = skip.shape[-2:], mode = "bilinear", align_corners = False)
        return torch.cat((projection(inputs), skip), dim = 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        skip1 = self.encoder1(inputs)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        features = self.bottleneck(self.pool(skip4))

        features = self.decoder4(self._upsample(features, skip4, self.up4))
        features = self.decoder3(self._upsample(features, skip3, self.up3))
        features = self.decoder2(self._upsample(features, skip2, self.up2))
        features = self.decoder1(self._upsample(features, skip1, self.up1))
        return self.output(features)
