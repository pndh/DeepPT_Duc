from dataloader import CustomDataset
from model import CustomModel
from torch.utils.data import DataLoader
import numpy as np
import cv2
import torch
from torchvision import transforms
import pickle
device = (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
data_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train, valid, test = CustomDataset("train_paths.txt", data_transform), CustomDataset("test_paths.txt", data_transform), CustomDataset("test_paths.txt", data_transform)
train_loader = DataLoader(train, batch_size=512, shuffle=True, num_workers = 4)
val_loader = DataLoader(valid, batch_size=512, shuffle=False, num_workers = 4)
test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers = 4)
model = CustomModel(train_loader, val_loader, 785)
# model.load_state_dict(torch.load("custom_model_final.pth", weights_only=True))
model.ae.load_state_dict(torch.load("ae_model.pth", weights_only = True))
model.mlp.load_state_dict(torch.load("mlp_model.pth", weights_only = True))
results = []
with torch.no_grad():
    for x, label, path in val_loader:
        x = x.to(device)
        pred = model(x)
        for p, true_label, pth in zip(pred, label, path):
            results.append((p.cpu(), true_label.cpu(), pth))

        # Lưu results ra file bằng pickle
    with open("results_wsi.pkl", "wb") as f:
        pickle.dump(results, f)
        
    print("Saved results to results.pkl")    