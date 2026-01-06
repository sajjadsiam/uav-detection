"""
Hybrid Attention Mechanism for UAV Aerial Image Object Detection
Combines Channel Attention, Spatial Attention, and Self-Attention mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel Attention Module (CAM)
    Focuses on 'what' is meaningful in the feature maps
    """
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (SAM)
    Focuses on 'where' is meaningful in the feature maps
    """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class SelfAttention(nn.Module):
    """
    Self-Attention Module
    Captures long-range dependencies in feature maps
    """
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        batch_size, C, width, height = x.size()
        
        # Query, Key, Value transformations
        proj_query = self.query_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)
        proj_value = self.value_conv(x).view(batch_size, -1, width * height)
        
        # Attention map
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        
        # Apply attention
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, width, height)
        
        # Residual connection
        out = self.gamma * out + x
        return out


class HybridAttentionModule(nn.Module):
    """
    Hybrid Attention Module combining Channel, Spatial, and Self-Attention
    """
    def __init__(self, in_channels, reduction_ratio=16, spatial_kernel=7, use_self_attention=True):
        super(HybridAttentionModule, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(spatial_kernel)
        self.use_self_attention = use_self_attention
        
        if use_self_attention:
            self.self_attention = SelfAttention(in_channels)
        
    def forward(self, x):
        # Apply channel attention
        x = x * self.channel_attention(x)
        
        # Apply spatial attention
        x = x * self.spatial_attention(x)
        
        # Apply self-attention for long-range dependencies
        if self.use_self_attention:
            x = self.self_attention(x)
        
        return x


class MultiScaleAttention(nn.Module):
    """
    Multi-Scale Attention for detecting objects at different scales
    Essential for UAV imagery with varying object sizes
    """
    def __init__(self, in_channels):
        super(MultiScaleAttention, self).__init__()
        self.scale1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.scale2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.scale3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 5, padding=2),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.fusion = nn.Conv2d(in_channels * 3, in_channels, 1)
        self.attention = HybridAttentionModule(in_channels)
    
    def forward(self, x):
        s1 = self.scale1(x)
        s2 = self.scale2(x)
        s3 = self.scale3(x)
        
        # Concatenate multi-scale features
        multi_scale = torch.cat([s1, s2, s3], dim=1)
        fused = self.fusion(multi_scale)
        
        # Apply hybrid attention
        attended = self.attention(fused)
        
        return attended + x  # Residual connection


class ContextAwareAttention(nn.Module):
    """
    Context-Aware Attention for understanding surrounding context
    Important for distinguishing objects in complex aerial scenes
    """
    def __init__(self, in_channels):
        super(ContextAwareAttention, self).__init__()
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )
        self.local_context = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        global_ctx = self.global_context(x)
        local_ctx = self.local_context(x)
        
        # Combine global and local context
        attention_weights = global_ctx * local_ctx
        
        return x * attention_weights


if __name__ == "__main__":
    # Test the hybrid attention modules
    print("Testing Hybrid Attention Modules...")
    
    # Test input
    batch_size = 2
    channels = 256
    height, width = 64, 64
    x = torch.randn(batch_size, channels, height, width)
    
    # Test Channel Attention
    ca = ChannelAttention(channels)
    ca_out = ca(x)
    print(f"Channel Attention output shape: {ca_out.shape}")
    
    # Test Spatial Attention
    sa = SpatialAttention()
    sa_out = sa(x)
    print(f"Spatial Attention output shape: {sa_out.shape}")
    
    # Test Self Attention
    self_attn = SelfAttention(channels)
    self_attn_out = self_attn(x)
    print(f"Self Attention output shape: {self_attn_out.shape}")
    
    # Test Hybrid Attention Module
    ham = HybridAttentionModule(channels)
    ham_out = ham(x)
    print(f"Hybrid Attention Module output shape: {ham_out.shape}")
    
    # Test Multi-Scale Attention
    msa = MultiScaleAttention(channels)
    msa_out = msa(x)
    print(f"Multi-Scale Attention output shape: {msa_out.shape}")
    
    # Test Context-Aware Attention
    caa = ContextAwareAttention(channels)
    caa_out = caa(x)
    print(f"Context-Aware Attention output shape: {caa_out.shape}")
    
    print("\nAll attention modules tested successfully!")
