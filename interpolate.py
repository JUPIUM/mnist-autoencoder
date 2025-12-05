# interpolate.py
import torch
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST
import torchvision.transforms as transforms

from model2 import MLPAutoencoder

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ds = MNIST('../data/mnist', train=True, download=True, transform=transforms.ToTensor())

z_dim = 8
model2 = MLPAutoencoder(z_dim=z_dim).to(device)
state = torch.load('../MLP.8.pth', map_location=device)
model2.load_state_dict(state)
model2.eval()

def get_flat(idx: int) -> torch.Tensor:
    """Return (1,784) float32 in [0,1] for the image at idx."""
    img = ds.data[idx].to(torch.float32) / 255.0   
    x = img.view(1, 784)                             
    return x

def interpolate(z1: torch.Tensor, z2: torch.Tensor, n_steps: int) -> torch.Tensor:

    alphas = torch.linspace(0, 1, n_steps, device=z1.device).unsqueeze(1)  
    z_path = (1 - alphas) * z1 + alphas * z2                               
    return z_path

def show_row(images, titles=None, figsize=(12, 3)):
    n = len(images)
    plt.figure(figsize=figsize)
    for i, img in enumerate(images, 1):
        plt.subplot(1, n, i)
        if torch.is_tensor(img):
            img = img.detach().cpu().numpy()
        plt.imshow(img, cmap='gray')
        if titles and i-1 < len(titles):
            plt.title(titles[i-1])
        plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    idx1 = int(input("First index (0..59999): ").strip())
    idx2 = int(input("Second index (0..59999): ").strip())
    n    = int(input("Number of interpolation steps (e.g., 8): ").strip())

    x1 = get_flat(idx1).to(device)  
    x2 = get_flat(idx2).to(device)  

    with torch.no_grad():
        # Encode
        z1 = model2.encode(x1) 
        z2 = model2.encode(x2)  

        # Interpolate in bottleneck
        z_path = interpolate(z1, z2, n_steps=n) 

        # Decode each point
        recons = model2.decode(z_path)           

    originals = [ds.data[idx1].numpy()/255.0] + [None]*n + [ds.data[idx2].numpy()/255.0]
    imgs = [originals[0]]
    titles = ["start"]
    for i in range(n):
        imgs.append(recons[i, 0])   
        titles.append(f"α={i/(n-1):.2f}" if n > 1 else "α=0")
    imgs.append(originals[-1])
    titles.append("end")

    show_row(imgs, titles)
