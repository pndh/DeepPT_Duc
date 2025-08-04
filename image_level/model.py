import torch.nn as nn
import os
import pandas as pd 
import numpy as np
import torch
from tqdm import tqdm
import torchvision
import pickle
from torchvision.models import resnet50
device = (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
import wandb
wandb.login(key="71e72bdb2e7887536a81cc8384a91aa118fac408")
wandb.init(project="gene-expression-prediction", name="AE-MLP-training-final", config={"epochs": 50, "lr": 0.0001})

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)  # hoặc kaiming_uniform_, normal_ tùy task
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class AutoEncoder(nn.Module):
    def __init__(self, n_inputs, n_hiddens, n_outputs):
        super(AutoEncoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(n_inputs,n_hiddens),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(n_hiddens,n_outputs),
            nn.ReLU()
        )
        
        self.apply(init_weights)

    def forward(self, x):
        # x = self.res(x)
        x = self.encoder(x)
        x = self.decoder(x)
        return x

    def encode(self, x):
        x = self.encoder(x)
        return x

class MLP_regression(nn.Module):
    def __init__(self, n_inputs, n_hiddens, n_outputs, dropout):
        super(MLP_regression, self).__init__()

        self.layer0 = nn.Sequential(
            #nn.Conv1d(in_channels=n_inputs, out_channels=n_hiddens,kernel_size=1, stride=1, bias=True),
            nn.Linear(n_inputs,n_hiddens),
            #nn.ReLU(),  ## 2020.03.26: for positive gene expression
            nn.Dropout(dropout)
            )
        
        #self.layer1 = nn.Conv1d(in_channels=n_hiddens, out_channels=n_outputs,kernel_size=1, stride=1, bias=True)
        self.layer1 = nn.Linear(n_hiddens, n_outputs)
        
        # ## ---- set bias of the last layer ----
        # if bias_init is not None:
        #     self.layer1.bias = bias_init
        
        self.apply(init_weights)

    ##-------------------------------------
    def forward(self, x):
        
        #print("x.shape - input of forward:", x.shape)    ## [n_tiles,512]
        x = self.layer0(x)
        x = self.layer1(x)

        #print("x.shape - before mean:", x.shape)        ## [n_tiles,512]

        # x = torch.mean(x, dim=0)                        ## sum over tiles
        #print("x.shape -- after mean:", x.shape)        ## [n_genes]                     

        return x  ## predicted gene_values [n_genes]
class Feature_Extraction(nn.Module):
    def __init__(self, model_type="load_from_saved_file"):
        super().__init__()

        if model_type == "load_from_internet":
            print("Loading")
            self.resnet = resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
            print("Loading done")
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
    

class CustomModel(nn.Module):
    def __init__(self, n_genes):
        super().__init__()
        
        self.ae = AutoEncoder(
            2048, 512,2048
        )

        self.mlp = MLP_regression(
            512, 512, n_genes, dropout = 0.2
        )
        self.ae = self.ae.to(device)
        self.mlp = self.mlp.to(device)
        self.train_set = train_set
        self.valid_set = valid_set
        feature_extractor = Feature_Extraction(model_type="load_from_internet")
        feature_extractor.to(device)
        feature_extractor.eval()
        self.res = feature_extractor
    
    def forward(self, x):
        x = self.res(x)
        x = self.ae.encode(x)
        x = self.mlp(x)

        return x

    def training_ae(self, train_set, epochs = 50):
        print("----------------Training AE---------------")
        optimizer = torch.optim.Adam(self.ae.parameters(), lr=0.0001)
        loss_fn = nn.MSELoss()
        loss_list = []
        best_lost = np.float("inf")
        best_epoch = None
        best_model = None
        for epoch in range(epochs):
            self.ae.train()
            for x, y in tqdm(train_set):
                optimizer.zero_grad()
                x = x.to(device)
                x = self.res(x)

                output = self.ae(x)
                loss = loss_fn(output, x)
                loss_list.append(loss.detach().cpu().numpy())
                loss.backward()