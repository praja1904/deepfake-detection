import torch
import torch.nn as nn
import torch.fft

class FrequencyDomainModule(nn.Module):
    def __init__(self, in_channels=3, out_dim=64):
        super().__init__()
        self.spatial_freq_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, out_dim), nn.ReLU()
        )
        self.temporal_freq_conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, out_dim), nn.ReLU()
        )

    def forward(self, video):
        B, C, T, H, W = video.shape
        
        # Spasial FFT
        idx = torch.linspace(0, T - 1, steps=min(4, T)).long()
        frames = video[:, :, idx, :, :].permute(0, 2, 1, 3, 4).reshape(B * len(idx), C, H, W)
        fft2 = torch.fft.fft2(frames, norm="ortho")
        fft2_feat = torch.cat([torch.abs(fft2), torch.angle(fft2)], dim=1)
        spatial_freq = self.spatial_freq_conv(fft2_feat).view(B, len(idx), -1).mean(dim=1)
        
        # Temporal FFT
        x = video.mean(dim=(3, 4))
        fft1 = torch.fft.fft(x, dim=-1, norm="ortho")
        temporal_freq = self.temporal_freq_conv(torch.abs(fft1))
        
        return spatial_freq + temporal_freq