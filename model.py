import torch
import torch.nn as nn
import torch.nn.functional as F

class autoencoderMLP4Layer(nn.Module):
    def __init__(self, N_input=784, N_bottleneck=8, N_output=784):
        super().__init__()
        self.input_shape = (1, 784)  
        N_hidden = 392

        # Layers
        self.fc1 = nn.Linear(N_input, N_hidden)        # 784 -> 392
        self.fc2 = nn.Linear(N_hidden, N_bottleneck)   # 392 -> 8
        self.fc3 = nn.Linear(N_bottleneck, N_hidden)   # 8 -> 392
        self.fc4 = nn.Linear(N_hidden, N_output)       # 392 -> 784

        self.type = 'MLP4'

    def encode(self, x):
        x = self.fc1(x)
        x = F.relu(x)    
        x = self.fc2(x)  
        x = F.relu(x)       
        return x    #output is bottleneck

    def decode(self, x):  #input is bottleneck
        x = self.fc3(x)
        x = F.relu(x)       
        x = self.fc4(x) 
        x = torch.sigmoid(x)
        return x

    def forward(self, x):
        return self.decode(self.encode(x))
