"""
U-Net model for image colorization with ResNet34 encoder.
Converts grayscale (1-channel) to RGB (3-channel) images.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ColorUNet(nn.Module):
    """
    U-Net architecture with ResNet34 encoder and decoder with skip connections.
    
    Input: Grayscale image (B, 1, H, W)
    Output: RGB image (B, 3, H, W)
    """
    
    def __init__(self, pretrained=True):
        super(ColorUNet, self).__init__()
        
        # Initial conv to convert 1-channel to 3-channel for pretrained weights
        self.input_conv = nn.Conv2d(1, 3, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(self.input_conv.weight)
        
        # Load pretrained ResNet34 as encoder
        resnet = models.resnet34(pretrained=pretrained)
        
        # Encoder layers (downsample path)
        self.encoder1 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu
        )  # -> (64, H/2, W/2)
        
        self.encoder2 = nn.Sequential(
            resnet.maxpool,
            resnet.layer1
        )  # -> (64, H/4, W/4)
        
        self.encoder3 = resnet.layer2  # -> (128, H/8, W/8)
        self.encoder4 = resnet.layer3  # -> (256, H/16, W/16)
        self.encoder5 = resnet.layer4  # -> (512, H/32, W/32)
        
        # Decoder layers (upsample path with skip connections)
        self.decoder5 = self._make_decoder_block(512, 256)  # -> (256, H/16, W/16)
        self.decoder4 = self._make_decoder_block(512, 128)  # 256 + 256 skip -> 128
        self.decoder3 = self._make_decoder_block(256, 64)   # 128 + 128 skip -> 64
        self.decoder2 = self._make_decoder_block(128, 64)   # 64 + 64 skip -> 64
        self.decoder1 = self._make_decoder_block(128, 32)   # 64 + 64 skip -> 32
        
        # Final output layer
        self.output_conv = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()  # Output in range [0, 1]
        )
    
    def _make_decoder_block(self, in_channels, out_channels):
        """Create a decoder block with upsampling and convolutions."""
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Grayscale input (B, 1, H, W)
        
        Returns:
            RGB output (B, 3, H, W)
        """
        # Convert 1-channel to 3-channel
        x = self.input_conv(x)
        
        # Encoder (downsample with skip connections)
        e1 = self.encoder1(x)      # (B, 64, H/2, W/2)
        e2 = self.encoder2(e1)     # (B, 64, H/4, W/4)
        e3 = self.encoder3(e2)     # (B, 128, H/8, W/8)
        e4 = self.encoder4(e3)     # (B, 256, H/16, W/16)
        e5 = self.encoder5(e4)     # (B, 512, H/32, W/32)
        
        # Decoder (upsample with skip connections)
        d5 = self.decoder5(e5)                          # (B, 256, H/16, W/16)
        d4 = self.decoder4(torch.cat([d5, e4], dim=1))  # (B, 128, H/8, W/8)
        d3 = self.decoder3(torch.cat([d4, e3], dim=1))  # (B, 64, H/4, W/4)
        d2 = self.decoder2(torch.cat([d3, e2], dim=1))  # (B, 64, H/2, W/2)
        d1 = self.decoder1(torch.cat([d2, e1], dim=1))  # (B, 32, H, W)
        
        # Output
        out = self.output_conv(d1)  # (B, 3, H, W)
        
        return out


def test_model():
    """Test model forward pass."""
    model = ColorUNet(pretrained=False)
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (2, 3, 256, 256), f"Expected (2, 3, 256, 256), got {y.shape}"
    print("Model test passed!")


if __name__ == "__main__":
    test_model()
