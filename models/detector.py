"""
UAV Aerial Image Object Detection Model with Hybrid Attention
Based on YOLOv8/YOLO architecture enhanced with hybrid attention mechanisms
"""

import torch
import torch.nn as nn
from hybrid_attention import (
    HybridAttentionModule,
    MultiScaleAttention,
    ContextAwareAttention
)


class Conv(nn.Module):
    """Standard convolution with batch normalization and activation"""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=None, groups=1, activation=True):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU() if activation else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck with residual connection"""
    def __init__(self, in_channels, out_channels, shortcut=True, groups=1, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = Conv(hidden_channels, out_channels, 3, 1, groups=groups)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x):
        return x + self.conv2(self.conv1(x)) if self.add else self.conv2(self.conv1(x))


class C3_Attention(nn.Module):
    """
    C3 module with integrated Hybrid Attention
    Enhanced CSPNet bottleneck with 3 convolutions and attention
    """
    def __init__(self, in_channels, out_channels, n=1, shortcut=True, groups=1, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv3 = Conv(2 * hidden_channels, out_channels, 1)
        self.m = nn.Sequential(
            *[Bottleneck(hidden_channels, hidden_channels, shortcut, groups, expansion=1.0) for _ in range(n)]
        )
        # Add hybrid attention
        self.attention = HybridAttentionModule(hidden_channels)

    def forward(self, x):
        x1 = self.m(self.conv1(x))
        x1 = self.attention(x1)  # Apply attention
        x2 = self.conv2(x)
        return self.conv3(torch.cat((x1, x2), dim=1))


class SPPF_Attention(nn.Module):
    """
    Spatial Pyramid Pooling - Fast (SPPF) with Attention
    Enhanced with context-aware attention for better feature extraction
    """
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = Conv(in_channels, hidden_channels, 1, 1)
        self.conv2 = Conv(hidden_channels * 4, out_channels, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        self.context_attention = ContextAwareAttention(hidden_channels * 4)

    def forward(self, x):
        x = self.conv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        out = torch.cat([x, y1, y2, y3], 1)
        out = self.context_attention(out)  # Apply context attention
        return self.conv2(out)


class UAV_AttentionDetector(nn.Module):
    """
    UAV Aerial Image Object Detector with Hybrid Attention Mechanism
    
    Architecture:
    - Backbone: CSPDarknet with Hybrid Attention
    - Neck: PANet with Multi-Scale Attention
    - Head: Detection heads with context-aware attention
    """
    def __init__(self, num_classes=80, width_mult=1.0, depth_mult=1.0):
        super().__init__()
        self.num_classes = num_classes
        
        # Calculate channel dimensions
        def make_divisible(x, divisor=8):
            return int((x + divisor / 2) // divisor) * divisor
        
        base_channels = [64, 128, 256, 512, 1024]
        channels = [make_divisible(c * width_mult) for c in base_channels]
        base_depth = [3, 6, 9, 3]
        depth = [max(round(d * depth_mult), 1) for d in base_depth]
        
        # Backbone with Hybrid Attention
        self.stem = Conv(3, channels[0], 6, 2, 2)  # P1/2
        
        self.stage1 = nn.Sequential(
            Conv(channels[0], channels[1], 3, 2),  # P2/4
            C3_Attention(channels[1], channels[1], depth[0])
        )
        
        self.stage2 = nn.Sequential(
            Conv(channels[1], channels[2], 3, 2),  # P3/8
            C3_Attention(channels[2], channels[2], depth[1])
        )
        
        self.stage3 = nn.Sequential(
            Conv(channels[2], channels[3], 3, 2),  # P4/16
            C3_Attention(channels[3], channels[3], depth[2])
        )
        
        self.stage4 = nn.Sequential(
            Conv(channels[3], channels[4], 3, 2),  # P5/32
            C3_Attention(channels[4], channels[4], depth[3]),
            SPPF_Attention(channels[4], channels[4])
        )
        
        # Neck with Multi-Scale Attention (PANet-like structure)
        # Upsampling path
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c3_up1 = C3_Attention(channels[4] + channels[3], channels[3], depth[3], shortcut=False)
        self.ms_attn1 = MultiScaleAttention(channels[3])
        
        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.c3_up2 = C3_Attention(channels[3] + channels[2], channels[2], depth[3], shortcut=False)
        self.ms_attn2 = MultiScaleAttention(channels[2])
        
        # Downsampling path
        self.down1 = Conv(channels[2], channels[2], 3, 2)
        self.c3_down1 = C3_Attention(channels[2] + channels[3], channels[3], depth[3], shortcut=False)
        self.ms_attn3 = MultiScaleAttention(channels[3])
        
        self.down2 = Conv(channels[3], channels[3], 3, 2)
        self.c3_down2 = C3_Attention(channels[3] + channels[4], channels[4], depth[3], shortcut=False)
        self.ms_attn4 = MultiScaleAttention(channels[4])
        
        # Detection heads for three scales
        self.detect_small = DetectionHead(channels[2], num_classes)   # P3 - small objects
        self.detect_medium = DetectionHead(channels[3], num_classes)  # P4 - medium objects
        self.detect_large = DetectionHead(channels[4], num_classes)   # P5 - large objects

    def forward(self, x):
        # Backbone
        x = self.stem(x)
        
        p2 = self.stage1(x)
        p3 = self.stage2(p2)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        
        # Neck - Upsampling with attention
        x = self.up1(p5)
        x = torch.cat([x, p4], 1)
        x = self.c3_up1(x)
        p4_out = self.ms_attn1(x)
        
        x = self.up2(p4_out)
        x = torch.cat([x, p3], 1)
        x = self.c3_up2(x)
        p3_out = self.ms_attn2(x)
        
        # Neck - Downsampling with attention
        x = self.down1(p3_out)
        x = torch.cat([x, p4_out], 1)
        x = self.c3_down1(x)
        p4_final = self.ms_attn3(x)
        
        x = self.down2(p4_final)
        x = torch.cat([x, p5], 1)
        x = self.c3_down2(x)
        p5_final = self.ms_attn4(x)
        
        # Detection heads
        out_small = self.detect_small(p3_out)    # For small objects
        out_medium = self.detect_medium(p4_final)  # For medium objects
        out_large = self.detect_large(p5_final)   # For large objects
        
        return [out_small, out_medium, out_large]


class DetectionHead(nn.Module):
    """Detection head for object detection"""
    def __init__(self, in_channels, num_classes, num_anchors=3):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # Prediction layers
        self.stem = Conv(in_channels, in_channels, 3, 1)
        self.cls_conv = nn.Conv2d(in_channels, num_anchors * num_classes, 1)
        self.box_conv = nn.Conv2d(in_channels, num_anchors * 4, 1)
        self.obj_conv = nn.Conv2d(in_channels, num_anchors * 1, 1)

    def forward(self, x):
        x = self.stem(x)
        cls_pred = self.cls_conv(x)
        box_pred = self.box_conv(x)
        obj_pred = self.obj_conv(x)
        
        return torch.cat([box_pred, obj_pred, cls_pred], 1)


def create_uav_detector(num_classes, model_size='m'):
    """
    Create UAV detector with different model sizes
    
    Args:
        num_classes: Number of object classes
        model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
    
    Returns:
        UAV_AttentionDetector model
    """
    size_config = {
        'n': (0.25, 0.33),  # width_mult, depth_mult
        's': (0.50, 0.33),
        'm': (0.75, 0.67),
        'l': (1.00, 1.00),
        'x': (1.25, 1.33)
    }
    
    width_mult, depth_mult = size_config.get(model_size, size_config['m'])
    return UAV_AttentionDetector(num_classes, width_mult, depth_mult)


if __name__ == "__main__":
    print("Testing UAV Attention Detector...")
    
    # Create model
    model = create_uav_detector(num_classes=10, model_size='m')
    
    # Test forward pass
    batch_size = 2
    img_size = 640
    x = torch.randn(batch_size, 3, img_size, img_size)
    
    outputs = model(x)
    
    print(f"\nModel created successfully!")
    print(f"Input shape: {x.shape}")
    print(f"Number of detection scales: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"Output {i+1} shape: {out.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
