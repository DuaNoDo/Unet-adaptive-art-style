# StyleID 기반 UNet

import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet_parts import *


class LightweightAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=8):
        super().__init__()
        self.channels = channels
        self.reduction_ratio = reduction_ratio
        reduced_channels = max(1, channels // reduction_ratio)
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, 1, 1),
            nn.Sigmoid()
        )
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1),
            nn.Sigmoid()
        )
        
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.gamma = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x):
        spatial_weights = self.spatial_attention(x)
        channel_weights = self.channel_attention(x)
        attention_weights = (self.alpha * spatial_weights + 
                           (1 - self.alpha) * channel_weights)
        out = x + self.gamma * (x * attention_weights)
        
        return out


class EnhancedStyleFeatureFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        reduced_channels = max(1, int(channels * 0.5))
        self.style_proj = nn.Linear(128, channels)
        
        self.adain = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.ReLU(inplace=True)
        )
        self.attention = LightweightAttention(channels, reduction_ratio=8)
        self.style_modulation = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1),
            nn.Sigmoid()
        )
        
        self.gamma = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, x, style_feat):
        if style_feat.dim() == 4:
            style_feat = style_feat.squeeze(-1).squeeze(-1)
        
        feat = self.style_proj(style_feat)
        params = self.adain(feat)
        mean, std = params.chunk(2, dim=1)
        
        x_norm = F.instance_norm(x)
        x_styled = x_norm * std.unsqueeze(-1).unsqueeze(-1) + mean.unsqueeze(-1).unsqueeze(-1)
        
        weights = self.style_modulation(x_styled)
        x_att = self.attention(x)
        
        out = x + self.gamma * (x_styled * weights + x_att)
        
        return out


class StyleFeatureFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduced_channels = max(1, int(channels * 0.7))
        self.style_proj = nn.Linear(128, channels)
        self.adain = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.ReLU(inplace=True)
        )
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, self.reduced_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.reduced_channels, channels, 1),
            nn.Sigmoid()
        )
        
        self.gamma = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, x, style_feat):
        if style_feat.dim() == 4:
            style_feat = style_feat.squeeze(-1).squeeze(-1)
        
        feat = self.style_proj(style_feat)
        params = self.adain(feat)
        mean, std = params.chunk(2, dim=1)
        
        x_norm = F.instance_norm(x)
        x_styled = x_norm * std.unsqueeze(-1).unsqueeze(-1) + mean.unsqueeze(-1).unsqueeze(-1)
        
        weights = self.channel_attention(x)
        
        out = x + self.gamma * (x_styled * weights)
        
        return out


class AdaptiveDetailUNet(nn.Module):
    def __init__(self, n_channels=4, n_classes=19, bilinear=False):
        super(AdaptiveDetailUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        factor = 0.8
        
        inc_channels = max(64, int(64 * factor))
        down1_channels = max(128, int(128 * factor))
        down2_channels = max(256, int(256 * factor))
        down3_channels = max(512, int(512 * factor))
        down4_channels = max(1024, int(1024 * factor))
        print(f"Channel configuration (20% reduction):")
        print(f"  inc: {inc_channels}")
        print(f"  down1: {down1_channels}")
        print(f"  down2: {down2_channels}")
        print(f"  down3: {down3_channels}")
        print(f"  down4: {down4_channels}")
        
        self.inc = DoubleConv(n_channels, inc_channels)
        self.down1 = Down(inc_channels, down1_channels)
        self.down2 = Down(down1_channels, down2_channels)
        self.down3 = Down(down2_channels, down3_channels)
        self.down4 = Down(down3_channels, down4_channels)
        self.art_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.style_post_processor = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True)
        )
        
        self.style_attention = LightweightAttention(128, reduction_ratio=4)
        self.style_fusion_inc = EnhancedStyleFeatureFusion(inc_channels)
        self.style_fusion_down1 = EnhancedStyleFeatureFusion(down1_channels)
        self.style_fusion_down2 = EnhancedStyleFeatureFusion(down2_channels)
        self.style_fusion_down3 = EnhancedStyleFeatureFusion(down3_channels)
        self.style_fusion_down4 = EnhancedStyleFeatureFusion(down4_channels)
        if bilinear:
            self.up1 = Up(down4_channels, down3_channels, bilinear)
            self.up2 = Up(down3_channels, down2_channels, bilinear)
            self.up3 = Up(down2_channels, down1_channels, bilinear)
            self.up4 = Up(down1_channels, inc_channels, bilinear)
        else:
            self.up1 = Up(down4_channels, down3_channels, bilinear)
            self.up2 = Up(down3_channels, down2_channels, bilinear)
            self.up3 = Up(down2_channels, down1_channels, bilinear)
            self.up4 = Up(down1_channels, inc_channels, bilinear)
        
        self.outc = OutConv(inc_channels, n_classes)
        
        self.detail_weights = nn.Parameter(torch.ones(n_classes))
        
        self.style_gamma = nn.Parameter(torch.tensor(1.5))
        self.style_temperature = nn.Parameter(torch.tensor(0.8))
        self.adaptive_scale = nn.Parameter(torch.tensor(1.2))
        self.register_buffer('gamma_min', torch.tensor(0.1))
        self.register_buffer('gamma_max', torch.tensor(2.0))
        self.register_buffer('temp_min', torch.tensor(0.1))
        self.register_buffer('temp_max', torch.tensor(5.0))
        self.register_buffer('scale_min', torch.tensor(0.5))
        self.register_buffer('scale_max', torch.tensor(2.0))
        
        self._initialize_weights()
        self._print_model_info()
    def _print_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\nModel Information:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        
        estimated_size_mb = (total_params * 4) / (1024 * 1024)
        print(f"  Estimated model file size: {estimated_size_mb:.2f} MB")
        print(f"  Note: GPU memory usage depends on batch size and image resolution")
    def forward(self, satellite_img, art_img=None):
        if art_img is None:
            feat = self.get_default_style_features(satellite_img.size(0))
        else:
            feat = self.art_encoder(art_img)
        
        feat_flat = feat.squeeze(-1).squeeze(-1)
        feat_proc = self.style_post_processor(feat_flat)
        feat_proc = feat_proc.unsqueeze(-1).unsqueeze(-1)
        feat_att = self.style_attention(feat_proc)
        
        x1 = self.inc(satellite_img)
        x1 = self.style_fusion_inc(x1, feat_att)
        
        x2 = self.down1(x1)
        x2 = self.style_fusion_down1(x2, feat_att)
        
        x3 = self.down2(x2)
        x3 = self.style_fusion_down2(x3, feat_att)
        
        x4 = self.down3(x3)
        x4 = self.style_fusion_down3(x4, feat_att)
        
        x5 = self.down4(x4)
        x5 = self.style_fusion_down4(x5, feat_att)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        masks_pred = self.outc(x)
        detail_weights = self.detail_weights.unsqueeze(0).expand(masks_pred.size(0), -1)
        return masks_pred, detail_weights
    def get_detail_weights(self):
        return self.detail_weights
    def get_style_parameters(self):
        gamma = torch.clamp(self.style_gamma, self.gamma_min, self.gamma_max)
        temperature = torch.clamp(self.style_temperature, self.temp_min, self.temp_max)
        scale = torch.clamp(self.adaptive_scale, self.scale_min, self.scale_max)
        return gamma, temperature, scale
    def get_default_style_features(self, batch_size):
        device = next(self.parameters()).device
        
        default = torch.zeros(batch_size, 128, device=device)
        gamma, temp, scale = self.get_style_parameters()
        
        default[:, 0] = gamma.item()
        default[:, 1] = temp.item()
        default[:, 2] = scale.item()
        
        if hasattr(self, 'default_style_mean'):
            default[:, 3:] = self.default_style_mean[3:].expand(batch_size, -1)
        else:
            default[:, 3:] = 0.5
        
        default = default.unsqueeze(-1).unsqueeze(-1)
        return default
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    def use_checkpointing(self):
        try:
            if hasattr(torch.utils.checkpoint, 'checkpoint'):
                self.inc = torch.utils.checkpoint.checkpoint_wrapper(self.inc)
                self.down1 = torch.utils.checkpoint.checkpoint_wrapper(self.down1)
                self.down2 = torch.utils.checkpoint.checkpoint_wrapper(self.down2)
                self.down3 = torch.utils.checkpoint.checkpoint_wrapper(self.down3)
                self.down4 = torch.utils.checkpoint.checkpoint_wrapper(self.down4)
                print("Checkpointing enabled for PyTorch 1.11+")
            else:
                print("Checkpointing not supported in this PyTorch version")
        except Exception as e:
            print(f"Checkpointing failed: {e}")
            print("Continuing without checkpointing")
