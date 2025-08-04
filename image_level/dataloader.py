import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class CustomDataset(Dataset):
    def __init__(self, txt_path, transform = None):
        with open(txt_path, "r") as f:
            self.paths = [line.strip() for line in f if line.strip()]
        self.transform = transform
    
    def __len__(self):
        return len(self.p)