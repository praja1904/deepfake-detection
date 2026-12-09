import torch
import torch.nn as nn
from .spatial_temporal_attention import SpatialTemporalAttentionModel
from .frequency_module import FrequencyDomainModule

class IntegratedDeepfakeDetector(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, num_layers=2, dropout=0.1, freq_dim=64, num_classes=2):
        super().__init__()
        # Gunakan baseline sebagai basis ekstraksi fitur
        self.st_attn = SpatialTemporalAttentionModel(
            embed_dim=embed_dim, num_heads=num_heads,
            num_layers=num_layers, dropout=dropout, num_classes=embed_dim
        )
        self.freq_module = FrequencyDomainModule(in_channels=3, out_dim=freq_dim)
        
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim + freq_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, video):
        B, C, T, H, W = video.shape
        
        # Ekstraksi Fitur ST-Attention
        x = video.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x = self.st_attn.normalize_frames(x)
        feat = self.st_attn.cnn(x)
        feat = self.st_attn.spatial_attn(feat)
        feat = self.st_attn.pool(feat).flatten(1)
        feat = self.st_attn.proj(feat).view(B, T, -1)
        feat = self.st_attn.temporal_attn(feat).mean(dim=1)

        # Ekstraksi Fitur Frekuensi
        freq_feat = self.freq_module(video)

        # Penggabungan & Klasifikasi
        fused = self.fusion(torch.cat([feat, freq_feat], dim=1))
        return self.classifier(fused)