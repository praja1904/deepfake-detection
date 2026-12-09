import torch

class Config:
    # Path Dataset (Disesuaikan dengan folder Anda)
    real_dir = "./data/real"
    fake_dir = "./data/fake"
    
    # Parameter Video & Dataset
    num_frames = 8           # Jumlah frame per video
    frame_size = 224         # Resolusi (lebar & tinggi)
    batch_size = 2           # Turunkan ke 1 jika memori penuh (OOM)
    num_workers = 0          # Gunakan 0 untuk Windows agar tidak error
    
    # Parameter Model
    embed_dim = 256
    num_heads = 8
    num_layers = 2           # Dikurangi agar ringan
    dropout = 0.1
    freq_channels = 64
    
    # Parameter Training
    epochs = 10
    lr = 1e-4
    weight_decay = 1e-5
    train_ratio = 0.70
    val_ratio = 0.15
    test_ratio = 0.15
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 42