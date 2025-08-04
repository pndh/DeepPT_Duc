from dataloader import CustomDataset
from model import CustomModel
from torch.utils.data import DataLoader
import numpy as np
import cv2
import torch
from torchvision import transforms

data_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train, valid, test = CustomDataset("train_paths.txt", data_transform), CustomDataset("test_paths.txt", data_transform), CustomDataset("test_paths.txt", data_transform)
train_loader = DataLoader(train, batch_size=512, shuffle=True, num_workers = 4)
val_loader = DataLoader(valid, batch_size=512, shuffle=False, num_workers = 4)
test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers = 4)
print("Done data")
model = CustomModel(train_loader, val_loader, 785)
model.train()
print("Done training")
model.evaluate()
# torch.save(model.state_dict(), "custom_model_final.pth")
