"""2D U-Net for multi-class brain tumour segmentation of BraTS axial slices.

The network takes a stack of the 4 MRI modalities (FLAIR, T1, T1ce, T2) as a
4-channel image and outputs per-pixel logits for 4 classes:
background, necrotic core, edema and enhancing tumour.

Architecture (with the default base_channels = 32):

    encoder1 (32) -> pool -> encoder2 (64) -> pool -> encoder3 (128) -> pool
    -> encoder4 (256) -> pool -> bottleneck (512)
    -> up + skip4 -> decoder4 (256) -> up + skip3 -> decoder3 (128)
    -> up + skip2 -> decoder2 (64)  -> up + skip1 -> decoder1 (32) -> 1x1 conv (4 classes)

Each "up" step bilinearly upsamples the decoder features to the size of the
matching encoder feature map, halves the channel count with a 1x1 convolution,
and concatenates the encoder (skip) features along the channel dimension.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional


class ConvBlock(nn.Module):
    """Two 3x3 convolutions, each followed by GroupNorm and ReLU.

    This is the basic building block of every encoder and decoder stage. Padding
    of 1 keeps the spatial size unchanged, so only pooling / upsampling changes
    the resolution.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Create the block.

        Args:
            in_channels: number of channels of the incoming feature map.
            out_channels: number of channels produced by both convolutions.
        """
        super().__init__()
        self.layers = nn.Sequential(
            # Bias is redundant because GroupNorm immediately re-centres the output.
            nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1, bias = False),
            # GroupNorm (8 groups) instead of BatchNorm: stable with the small batch sizes we train with.
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace = True),
            nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1, bias = False),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace = True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the two conv-norm-ReLU layers to a (N, in_channels, H, W) tensor."""
        return self.layers(inputs)


class UNet(nn.Module):
    """Encoder-decoder U-Net with skip connections (Ronneberger et al., 2015).

    Four down-sampling stages, a bottleneck, and four up-sampling stages. Input
    height and width do not need to be divisible by 16, because each upsampling
    step resizes to the exact size of its skip connection.
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 4, base_channels: int = 32) -> None:
        """Build all encoder, decoder and projection layers.

        Args:
            in_channels: number of input channels (4 MRI modalities).
            out_channels: number of output classes (background + 3 tumour labels).
            base_channels: width of the first stage; each deeper stage doubles it.
        """
        super().__init__()
        # Channel width per depth level: [32, 64, 128, 256, 512] for base_channels = 32.
        channels = [base_channels * (2 ** index) for index in range(5)]

        # Contracting path: each encoder doubles the channels; pooling halves H and W.
        self.encoder1 = ConvBlock(in_channels, channels[0])
        self.encoder2 = ConvBlock(channels[0], channels[1])
        self.encoder3 = ConvBlock(channels[1], channels[2])
        self.encoder4 = ConvBlock(channels[2], channels[3])
        self.bottleneck = ConvBlock(channels[3], channels[4])
        self.pool = nn.MaxPool2d(kernel_size = 2)

        # Expanding path. Each `up*` is a 1x1 conv that halves the channels after upsampling,
        # so that after concatenating the skip connection the decoder sees 2x the target width
        # (e.g. 256 upsampled + 256 skip = 512 channels into decoder4).
        self.up4 = nn.Conv2d(channels[4], channels[3], kernel_size = 1)
        self.decoder4 = ConvBlock(channels[4], channels[3])
        self.up3 = nn.Conv2d(channels[3], channels[2], kernel_size = 1)
        self.decoder3 = ConvBlock(channels[3], channels[2])
        self.up2 = nn.Conv2d(channels[2], channels[1], kernel_size = 1)
        self.decoder2 = ConvBlock(channels[2], channels[1])
        self.up1 = nn.Conv2d(channels[1], channels[0], kernel_size = 1)
        self.decoder1 = ConvBlock(channels[1], channels[0])
        # Final 1x1 conv maps features to one logit per class at every pixel.
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size = 1)

    @staticmethod
    def _upsample(inputs: torch.Tensor, skip: torch.Tensor, projection: nn.Module) -> torch.Tensor:
        """Upsample `inputs` to the size of `skip`, project channels, and concatenate with `skip`.

        Args:
            inputs: decoder features from the deeper level.
            skip: encoder features from the same level (the skip connection).
            projection: 1x1 conv that halves the channel count of `inputs`.

        Returns:
            Tensor of shape (N, 2 * skip_channels, H_skip, W_skip).
        """
        # Bilinear resize to the skip's exact spatial size (handles odd sizes without cropping).
        inputs = functional.interpolate(inputs, size = skip.shape[-2:], mode = "bilinear", align_corners = False)
        return torch.cat((projection(inputs), skip), dim = 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Segment a batch of slices.

        Args:
            inputs: (N, in_channels, H, W) normalised MRI slices.

        Returns:
            (N, out_channels, H, W) raw class logits (apply softmax/argmax outside).
        """
        # Encoder: keep each stage's output as a skip connection for the decoder.
        skip1 = self.encoder1(inputs)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        features = self.bottleneck(self.pool(skip4))

        # Decoder: upsample, merge with the matching skip connection, then refine.
        features = self.decoder4(self._upsample(features, skip4, self.up4))
        features = self.decoder3(self._upsample(features, skip3, self.up3))
        features = self.decoder2(self._upsample(features, skip2, self.up2))
        features = self.decoder1(self._upsample(features, skip1, self.up1))
        return self.output(features)
