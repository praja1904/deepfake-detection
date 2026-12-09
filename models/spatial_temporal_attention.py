import torch
import torch.nn as nn
import torchvision.models as models

class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return x * self.sigmoid(self.conv(x))

class TemporalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    def forward(self, x):
        return self.encoder(x)

class SpatialTemporalAttentionModel(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, num_layers=2, dropout=0.1, num_classes=2):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2]) 
        self.spatial_attn = SpatialAttention(512)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(512, embed_dim)
        self.temporal_attn = TemporalAttention(embed_dim, num_heads, num_layers, dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)

    @staticmethod
    def normalize_frames(frames):
        mean = frames.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = frames.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (frames - mean) / std

    def forward(self, video):
        B, C, T, H, W = video.shape
        x = video.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x = self.normalize_frames(x)

        feat = self.cnn(x)
        feat = self.spatial_attn(feat)
        feat = self.pool(feat).flatten(1)
        feat = self.proj(feat).view(B, T, -1)
        feat = self.temporal_attn(feat).mean(dim=1)
        
        return self.classifier(feat)