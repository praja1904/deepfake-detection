import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" # Mencegah error OpenMP

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

class DeepfakeVideoDataset(Dataset):
    def __init__(self, real_dir, fake_dir, num_frames=8, frame_size=224):
        self.samples = []

        for directory, label in ((real_dir, 0), (fake_dir, 1)):
            if not os.path.isdir(directory):
                raise FileNotFoundError(f"Folder dataset tidak ditemukan: {directory}")
            files = sorted(
                f for f in os.listdir(directory)
                if f.lower().endswith(".mp4")
            )
            self.samples.extend(
                (os.path.join(directory, filename), label)
                for filename in files
            )

        if not self.samples:
            raise ValueError("Tidak ada file video .mp4 di folder real dan fake.")

        print(f"Total video ditemukan: {len(self.samples)}")
        self.num_frames = num_frames
        self.frame_size = frame_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Video tidak dapat dibuka: {path}")

        frames = []
        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count > 0:
                indices = np.linspace(
                    0, frame_count - 1, self.num_frames
                ).astype(int)
                for frame_index in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                    ret, frame = cap.read()
                    if ret:
                        frames.append(frame)
            else:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(frame)
        finally:
            cap.release()

        if not frames:
            raise RuntimeError(f"Tidak ada frame yang dapat dibaca dari video: {path}")

        while len(frames) < self.num_frames:
            frames.append(frames[-1])

        frames = frames[:self.num_frames]
        frames = [
            cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                (self.frame_size, self.frame_size)
            )
            for frame in frames
        ]

        arr = np.stack(frames).astype(np.float32) / 255.0
        arr = np.transpose(arr, (3, 0, 1, 2))
        video = torch.from_numpy(arr)
        return video, torch.tensor(label, dtype=torch.long)


def split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio <= 0 for ratio in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("Rasio train, validation, dan test harus positif dan berjumlah 1.")

    labels = np.asarray([label for _, label in dataset.samples])
    indices = np.arange(len(labels))
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Dataset harus berisi video dari kelas real dan fake.")

    try:
        train_val_indices, test_indices = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=seed,
            stratify=labels,
        )
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=val_ratio / (train_ratio + val_ratio),
            random_state=seed,
            stratify=labels[train_val_indices],
        )
    except ValueError as exc:
        raise ValueError(
            "Jumlah video per kelas terlalu sedikit untuk split train/validation/test "
            "terstratifikasi. Tambahkan data pada setiap kelas."
        ) from exc

    return (
        torch.utils.data.Subset(dataset, train_indices.tolist()),
        torch.utils.data.Subset(dataset, val_indices.tolist()),
        torch.utils.data.Subset(dataset, test_indices.tolist()),
    )