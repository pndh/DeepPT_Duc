import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class CustomDataset(Dataset):
    def __init__(self, txt_path, transform=None, path = "A1"):
        with open(txt_path, 'r') as f:
            self.paths = [line.strip() for line in f if line.strip() if line.split("/")[-1].startswith(path)]
        self.transform = transform
    
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, idx):
        sample_path = self.paths[idx]
        sample = np.load(sample_path, allow_pickle=True).item()

        image = sample['image']   # NumPy array (H, W, C), dtype uint8
        label = sample['label']   # NumPy array (float values)

        # Apply transforms (e.g., ToTensor + Normalize)
        if self.transform:
            image = self.transform(image)  # Output: torch.Tensor [C, H, W]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0  # fallback

        label = np.array(label, dtype=np.float32)  # Tensor
        label = torch.from_numpy(label)
        return image, label, sample_path
