import os
import pandas as pd
import numpy as np
import openslide
from utils import evaluate_tile, macenko_normalizer
from PIL import Image
import torch
from torch import nn
import torchvision
from torchvision.models import resnet50
import torchvision.transforms as transforms
color_norm = macenko_normalizer()
import sys
mag_assumed = 40
evaluate_edge = True
evaluate_color = False
save_tile_file = True
extract_pretrained_features = True

## evaluate tile
edge_mag_thrsh = 15
edge_fraction_thrsh = 0.5

mag_selected = 20
tile_size = 512
mask_downsampling = 16
mask_tile_size = int(np.ceil(tile_size/mask_downsampling))

ROOT = "../TCGA_data/CESC_slides_data/"
OUTPUT_DIR = "../TCGA_data/CESC_features/"
index_file = sys.argv[1]
with open(f"/home/jovyan/shared/tienhuu060102/ducntm/ducntm/svs_split_lists/svs_part_{index_file}.txt") as f:
    full_files = [line.strip() for line in f if line.strip()]
device = (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
class Feature_Extraction(nn.Module):
    def __init__(self, model_type="load_from_saved_file"):
        super().__init__()

        if model_type == "load_from_internet":
            self.resnet = resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        elif model_type == "load_from_saved_file":
            self.resnet = resnet50(weights=None)
        else:
            print("cannot find model_type can only be load_from_internet or load_from_saved_file")

        
    def forward(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)

        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)
        return x
    
model = Feature_Extraction(model_type="load_from_internet")
model.to(device)
model.eval()
batch_size = 256
torch_resize = transforms.Resize(224)
data_transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                         std=[0.229, 0.224, 0.225])
                                    ])
def preprocess(path):
    slide = openslide.OpenSlide(path)
    
    ## magnification max
    if openslide.PROPERTY_NAME_OBJECTIVE_POWER in slide.properties:
        mag_max = slide.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER]
        print("mag_max:", mag_max)
        mag_original = mag_max
    else:
        print("[WARNING] mag not found, assuming: {mag_assumed}")
        mag_max = mag_assumed
        mag_original = 0

    ## downsample_level
    downsampling = int(int(mag_max)/mag_selected)
    print(f"downsampling: {downsampling}")


    px0, py0 = slide.level_dimensions[0]
    tile_size0 = int(tile_size * downsampling)
    print(f"px0: {px0}, py0: {py0}, tile_size0: {tile_size0}")

    n_rows,n_cols = int(py0/tile_size0), int(px0/tile_size0)
    print(f"n_rows: {n_rows}, n_cols: {n_cols}")

    n_tiles_total = n_rows * n_cols
    print(f"n_tiles_total: {n_tiles_total}")

    img_mask = np.full((int((n_rows)*mask_tile_size),int((n_cols)*mask_tile_size),3),255).astype(np.uint8)
    mask = np.full((int((n_rows)*mask_tile_size),int((n_cols)*mask_tile_size),3),255).astype(np.uint8)

    tiles_list = []
    n_tiles = 0
    for row in range(n_rows):
        for col in range(n_cols):
            tile = slide.read_region((col*tile_size0, row*tile_size0),\
                                    level=0, size=[tile_size0, tile_size0]) ## RGBA image
            tile = tile.convert("RGB")
        
            if tile.size[0] == tile_size0 and tile.size[1] == tile_size0:
                tile = tile.resize((tile_size, tile_size))

                mask_tile = np.array(tile.resize((mask_tile_size, mask_tile_size)))
                img_mask[int(row*mask_tile_size):int((row+1)*mask_tile_size),\
                     int(col*mask_tile_size):int((col+1)*mask_tile_size),:] = mask_tile
                tile = np.array(tile)


                select = evaluate_tile(tile, edge_mag_thrsh, edge_fraction_thrsh)

                if select == 1:
                    tile_norm = Image.fromarray(color_norm.transform(tile))
                    mask_tile_norm = np.array(tile_norm.resize((mask_tile_size, mask_tile_size)))
                    mask[int(row*mask_tile_size):int((row+1)*mask_tile_size),\
                     int(col*mask_tile_size):int((col+1)*mask_tile_size),:] = mask_tile_norm  
                    
                    tile_norm = data_transform(torch_resize(tile_norm)).unsqueeze(0).to(device)
                    
                    tiles_list.append(tile_norm)
                    n_tiles += 1
                    # print(n_tiles)
    tiles = torch.cat(tiles_list, dim=0)
    print("tiles.shape:", tiles.shape)
    features = []
    for idx_start in range(0, n_tiles, batch_size):
        idx_end = idx_start + min(batch_size, n_tiles - idx_start)
        feature = model(tiles[idx_start:idx_end])
        features.append(feature.detach().cpu().numpy())
    
    features = np.concatenate(features)
    return features
i = 0
from tqdm import tqdm
for file in tqdm(full_files):
    path_base = ".".join(file.split(".")[0:2])
    output_path = os.path.join(OUTPUT_DIR, f"{path_base}.npy")

    if os.path.exists(output_path):
        print(f"⚠️ Skipping {file} (features already exist)")
        continue

    print(f"🔄 Processing {file}")
    features = preprocess(os.path.join(ROOT, file))
    print("features.shape:", features.shape)

    np.save(output_path, features)
    print(f"✅ Saved: {output_path}")
