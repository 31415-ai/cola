import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.init as init

import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import math
from torch.nn import functional as F

image = Image.open('glyph.png').convert('L')
image = image.resize((80, 80)) 
image = np.array(image)      

image = image / 255        
image = image.reshape(1, 1, 80, 80)
#print(image)

from safetensors.torch import load_file, save_file

weights = load_file("cola-100k.safetensors")

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        
        self.layer = nn.Sequential(
          nn.Conv2d(1, 192, kernel_size=5, stride=2, padding=2), 
          nn.ReLU(),  
          nn.Conv2d(192, 192, kernel_size=5, stride=1, padding=2),
          nn.ReLU(), 
          nn.Conv2d(192, 192, kernel_size=5, stride=1, padding=2), 
          nn.ReLU(),
          nn.Conv2d(192, 192, kernel_size=5, stride=1, padding=2),
        )

        self.dense_layer = nn.Sequential(
            nn.Linear(192, 192), 
            #nn.LeakyReLU()                                          
            nn.ReLU(),
            nn.Linear(192, 192),                                              
        ) 

        self.linear_layer = nn.Linear(in_features=4, out_features=192)
        self.layer_norm = nn.LayerNorm(normalized_shape=192)
        
    def forward(self, input):
      cnn = self.layer(input)

      x = np.linspace(0, 1, 40)
      y = np.linspace(0, 1, 40)
      xv, yv = np.meshgrid(x, y, indexing='xy')
      coords = np.stack([xv, yv, 1 - xv, 1 - yv], axis=-1)

      cnn = cnn + self.linear_layer(torch.from_numpy(coords).float().to(input.device)).permute(2, 0, 1).unsqueeze(0)
      cnn = cnn.flatten(2).transpose(1, 2)

      cnn = self.dense_layer(self.layer_norm(cnn))

      return cnn

class SlotAttention(nn.Module):
    def __init__(self):
        super(SlotAttention, self).__init__()

        self.mu = nn.Parameter(torch.zeros(1, 1, 128))  
        self.ell = nn.Parameter(torch.zeros(1, 1, 128)) 
        
        g = torch.Generator().manual_seed(20260721)
        self.epsilon = torch.randn(3, 128, generator=g)

        self.input_norm = nn.LayerNorm(normalized_shape=192)
        self.z_norm = nn.LayerNorm(normalized_shape=128)
        self.dense_norm = nn.LayerNorm(normalized_shape=128)

        self.keys = nn.Linear(192, 128, bias=False)
        self.values = nn.Linear(192, 128, bias=False)
        self.queries = nn.Linear(128, 128, bias=False)

        self.gru_layer = nn.GRUCell(128, 128)

        self.dense_layer = nn.Sequential(
          nn.Linear(128, 256),
          nn.ReLU(),
          nn.Linear(256, 128)
        )

    def forward(self, input):
        input1 = self.input_norm(input)
        epsilon = self.epsilon.type_as(self.mu)
        Z = self.mu + torch.exp(self.ell) * epsilon

        Z = Z.expand(input.size(0), -1, -1)
        K = self.keys(input1)
        V = self.values(input1)

        for _ in range(3):
            Q = self.queries(self.z_norm(Z))

            scores = Q @ K.transpose(-2, -1)

            d_k = Q.size(-1)
            scaled_scores = scores / math.sqrt(d_k)

            attn = F.softmax(scaled_scores, dim=-2)

            weights = attn + 1e-8
            weights = weights / weights.sum(dim=-1, keepdim=True)

            out = weights @ V

            Z = self.gru_layer(
                out.flatten(0, 1),
                Z.flatten(0, 1)
            )

            Z = Z.reshape(input.size(0), 3, 128)

            Z = Z + self.dense_layer(self.dense_norm(Z))

        return Z, attn


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.projection = nn.Linear(128, 192)

        self.position = nn.Parameter(torch.zeros(1, 192, 16, 16))

        self.decoder = nn.Sequential(
          nn.Conv2d(192, 1024, kernel_size=1, stride=1, padding=0),
          nn.ReLU(),
          nn.Conv2d(1024, 1024, kernel_size=1, stride=1, padding=0),
          nn.ReLU(),
          nn.Conv2d(1024, 1024, kernel_size=1, stride=1, padding=0),
          nn.ReLU(),
          nn.Conv2d(1024, 1025, kernel_size=1, stride=1, padding=0)
        )

        self.composition = nn.Conv2d(1024, 1024, 1, bias=False)
        
    def forward(self, input):
      slots = self.projection(input)
      slots = slots.reshape(input.size(0) * 3, 192, 1, 1)
      slots = slots + self.position

      slots = self.decoder(slots)
      slots = slots.reshape(input.size(0), 3, 1025, 16, 16)

      comp = slots[:, :, :1024]
      masks = slots[:, :, 1024:]
      masks = masks.softmax(dim=1)

      rec = comp * masks
      rec = rec.sum(dim=1)
      rec = self.composition(rec)

      return masks, rec



clean_state_dict = {
    k.removeprefix("cnn."): v 
    for k, v in weights.items()
    if k.startswith("cnn.")
}

device = "cuda" if torch.cuda.is_available() else "cpu"
cnn = CNN().to(device)
cnn.load_state_dict(clean_state_dict)
cnn.eval()

clean_state_dict = {
    k.removeprefix("slot."): v 
    for k, v in weights.items()
    if k.startswith("slot.")
}
slot = SlotAttention().to(device)
slot.load_state_dict(clean_state_dict)
slot.eval()

clean_state_dict = {
    k.removeprefix("decoder."): v 
    for k, v in weights.items()
    if k.startswith("decoder.")
}
decoder = Decoder().to(device)
decoder.load_state_dict(clean_state_dict)
decoder.eval()


with torch.inference_mode():
    x = torch.from_numpy(image).float().to(device)
    features = cnn(x)
    Z, attn = slot(features)
    masks, rec = decoder(Z)

    attn = attn.reshape(x.size(0), 3, 40, 40)

fig, axes = plt.subplots(1, 3)

for i in range(3):
    axes[i].imshow(
        masks[0, i, 0].cpu().numpy(),
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[i].set_title(f"Slot {i+1}")
    axes[i].axis("off")

plt.show()