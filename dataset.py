import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" # Mencegah error OpenMP

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class DeepfakeVideoDataset(Dataset):
    def __init__(self, real_dir, fake_dir, num_frames=8, frame_size=224):
        self.samples = []
        
        if os.path.exists(real_dir):
            for f in os.listdir(real_dir):
                if f.lower().endswith('.mp4'):
                    self.samples.append((os.path.join(real_dir, f), 0)) # 0 = Real
                    
        if os.path.exists(fake_dir):
            for f in os.listdir(fake_dir):
                if f.lower().endswith('.mp4'):
                    self.samples.append((os.path.join(fake_dir, f), 1)) # 1 = Fake
                
        print(f"Total video ditemukan: {len(self.samples)}")
        self.num_frames = num_frames
        self.frame_size = frame_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        cap = cv2.VideoCapture(path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(frame)
        cap.release()

        # Jika video rusak atau terlalu pendek
        if len(frames) < self.num_frames:
            if len(frames) > 0:
                frames = [frames[0]] * self.num_frames
            else:
                frames = [np.zeros((self.frame_size, self.frame_size, 3))] * self.num_frames
        else:
            # Ambil frame secara merata
            idxs = np.linspace(0, len(frames) - 1, self.num_frames).astype(int)
            frames = [frames[i] for i in idxs]

        arr = np.stack(frames).astype(np.float32) / 127.5 - 1.0  # Normalisasi [-1, 1]
        arr = np.transpose(arr, (3, 0, 1, 2))  # (C, T, H, W)
        return torch.from_numpy(arr), torch.tensor(label, dtype=torch.long)