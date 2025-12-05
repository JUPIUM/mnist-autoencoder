
import torch
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST
import torchvision.transforms as transforms

from model import autoencoderMLP4Layer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_set = MNIST('./data/mnist', train=True, download=True, transform=transforms.ToTensor())

z_dim = 8
model = autoencoderMLP4Layer(N_bottleneck=z_dim).to(device)
state = torch.load('MLP.8.pth', map_location=device)
model.load_state_dict(state)
model.eval()

def show_triplet(clean, noisy, rec):
    f = plt.figure(figsize=(9, 3))

    f.add_subplot(1, 3, 1)
    plt.imshow(clean, cmap='gray')
    plt.title("Original")
    plt.axis('off')

    f.add_subplot(1, 3, 2)
    plt.imshow(noisy, cmap='gray')
    plt.title("Noisy Input")
    plt.axis('off')

    f.add_subplot(1, 3, 3)
    plt.imshow(rec, cmap='gray')
    plt.title("Denoised Output")
    plt.axis('off')

    plt.show()

while True:
    raw = input("Enter an index between 0 and 59999 (or 'q' to quit): ").strip()
    if raw.lower() == 'q':
        break

    try:
        idx = int(raw)
        if idx < 0 or idx >= len(train_set.data):
            print("Index out of range.")
            continue

        clean = train_set.data[idx].to(torch.float32) / 255.0

        noise_factor = 0.5
        noise = torch.rand_like(clean) * noise_factor
        noisy = (clean + noise).clamp(0., 1.)

        x_noisy = noisy.view(1, 784).to(device)

        with torch.no_grad():
            rec = model(x_noisy)

        if rec.dim() == 4:
            rec = rec.squeeze(0).squeeze(0).cpu().numpy()
        else:
            rec = rec.view(28, 28).cpu().numpy()

      
        show_triplet(clean.numpy(), noisy.numpy(), rec)

    except ValueError:
        print("Please enter an integer index or 'q'.")
