import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from config import Config
from dataset import DeepfakeVideoDataset
from models.spatial_temporal_attention import SpatialTemporalAttentionModel
from models.integrated_model import IntegratedDeepfakeDetector
from train import evaluate_model

def run_eval(model_type="integrated", ckpt="checkpoints/integrated_best.pth"):
    cfg = Config()
    device = cfg.device

    dataset = DeepfakeVideoDataset(cfg.real_dir, cfg.fake_dir, cfg.num_frames, cfg.frame_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    if model_type == "baseline":
        model = SpatialTemporalAttentionModel(
            embed_dim=cfg.embed_dim, num_heads=cfg.num_heads,
            num_layers=cfg.num_layers, dropout=cfg.dropout
        ).to(device)
    else:
        model = IntegratedDeepfakeDetector(
            embed_dim=cfg.embed_dim, num_heads=cfg.num_heads,
            num_layers=cfg.num_layers, dropout=cfg.dropout, freq_dim=cfg.freq_channels
        ).to(device)

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"Berhasil memuat model dari {ckpt}")
    else:
        print(f"Peringatan: File {ckpt} tidak ditemukan!")
        return

    metrics = evaluate_model(model, loader, nn.CrossEntropyLoss(), device)
    print(f"=== Hasil Evaluasi [{model_type}] ===")
    for k, v in metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="integrated", choices=["baseline", "integrated"])
    parser.add_argument("--ckpt", type=str, default="checkpoints/integrated_best.pth")
    args = parser.parse_args()
    run_eval(args.model, args.ckpt)