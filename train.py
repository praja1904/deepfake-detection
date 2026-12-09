import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam

from config import Config
from dataset import DeepfakeVideoDataset, split_dataset
from models.spatial_temporal_attention import SpatialTemporalAttentionModel
from models.integrated_model import IntegratedDeepfakeDetector
from utils import set_seed, compute_metrics

def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for video, label in loader:
            video, label = video.to(device), label.to(device)
            logits = model(video)
            loss = criterion(logits, label)
            total_loss += loss.item() * video.size(0)
            
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics

def main(model_type="baseline"):
    cfg = Config()
    set_seed(cfg.seed)
    device = cfg.device
    print(f"Menggunakan device: {device}")

    # Load Data
    dataset = DeepfakeVideoDataset(
        cfg.real_dir, cfg.fake_dir,
        num_frames=cfg.num_frames, frame_size=cfg.frame_size
    )
    
    train_ds, val_ds, test_ds = split_dataset(
        dataset,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )
    print(
        f"Split data: train={len(train_ds)}, validation={len(val_ds)}, "
        f"test={len(test_ds)} (test tidak digunakan saat training)"
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # Pilih Model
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

    print(f"Memulai training model: {model_type}")
    optimizer = Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()

    os.makedirs("checkpoints", exist_ok=True)
    best_f1 = float("-inf")

    # Loop Training
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        for video, label in train_loader:
            video, label = video.to(device), label.to(device)
            optimizer.zero_grad()
            logits = model(video)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * video.size(0)
            
        train_loss /= len(train_loader.dataset)
        metrics = evaluate_model(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch:02d}/{cfg.epochs} | Train Loss: {train_loss:.4f} | Val Acc: {metrics['accuracy']:.4f} | Val F1: {metrics['f1']:.4f} | Val AUC: {metrics['auc']:.4f}")

        # Simpan model terbaik
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(model.state_dict(), f"checkpoints/{model_type}_best.pth")
            print(f"  -> Model disimpan (F1={best_f1:.4f})")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline", choices=["baseline", "integrated"])
    args = parser.parse_args()
    main(model_type=args.model)