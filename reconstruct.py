import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST
import torchvision.transforms as transforms


from model import autoencoderMLP4Layer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_transform = transforms.Compose([transforms.ToTensor()])  # [0,1]
train_set = MNIST('./data/mnist', train=True, download=True, transform=train_transform)

z_dim = 8
weights_path = 'MLP.8.pth'  
model = autoencoderMLP4Layer(N_bottleneck=z_dim).to(device)

state = torch.load(weights_path, map_location=device)
model.load_state_dict(state)
model.eval()  # Set model to evaluation mode for inference

def show_pair(img28, rec28, title_left='input', title_right='reconstruction'):
    f = plt.figure()
    f.add_subplot(1, 2, 1)
    plt.imshow(img28, cmap='gray')
    plt.title(title_left)
    plt.axis('off')

    f.add_subplot(1, 2, 2)
    plt.imshow(rec28, cmap='gray')
    plt.title(title_right)
    plt.axis('off')

    plt.show()

while True:
    try:
        raw = input("Enter an index between 0 and 59999 (or 'q' to quit): ").strip()
        if raw.lower() == 'q':
            break

        idx = int(raw)
        if idx < 0 or idx >= len(train_set.data):
            print("Index out of range. Try again.")
            continue

       
        img_u8 = train_set.data[idx]           
        img = img_u8.to(torch.float32) / 255.0 

     
        x = img.view(1, 784)              

 
        with torch.no_grad():
            x = x.to(device)
            out = model(x) 

        if out.dim() == 4:
            rec = out.squeeze(0).squeeze(0).cpu().numpy() 
        else:
            rec = out.view(28, 28).cpu().numpy()

        show_pair(img.numpy(), rec)

    except ValueError:
        print("Please enter an integer index or 'q' to quit.")
