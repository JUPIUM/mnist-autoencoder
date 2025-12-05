#!/usr/bin/env python3
import argparse
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt

from model import autoencoderMLP4Layer

def load_model(weights_path: str, z_dim: int = 8, device: str = None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = autoencoderMLP4Layer(N_bottleneck=z_dim).to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, device

def load_dataset(data_dir: str = './data/mnist'):
    transform = T.Compose([T.ToTensor()])
    ds = MNIST(data_dir, train=True, download=True, transform=transform)
    return ds

def to_flat_784(img_t: torch.Tensor) -> torch.Tensor:
    x = img_t.view(1, -1).to(torch.float32)
    return x

def model_forward_robust(model, x):
    with torch.no_grad():
        out = model(x)
    if out.dim() == 2 and out.shape[1] == 784:
        out_img = out.view(1, 28, 28).cpu()
    elif out.dim() == 4 and out.shape[-2:] == (28, 28):
        out_img = out.squeeze(0).cpu()
    else:
        raise RuntimeError(f"Unexpected model output shape: {tuple(out.shape)}")
    return out_img

def fig_reconstruction(ds, model, device, idx: int):
    img, label = ds[idx]
    x = to_flat_784(img).to(device)
    out_img = model_forward_robust(model, x)
    f = plt.figure(figsize=(6,3))
    f.suptitle(f"Reconstruction (idx={idx}, label={label})", fontsize=10)
    ax1 = f.add_subplot(1,2,1); ax1.imshow(img.squeeze(0), cmap='gray'); ax1.set_title("Input"); ax1.axis('off')
    ax2 = f.add_subplot(1,2,2); ax2.imshow(out_img.squeeze(0), cmap='gray'); ax2.set_title("Reconstruction"); ax2.axis('off')
    plt.tight_layout()
    plt.show()

def fig_denoise(ds, model, device, idx: int, noise_level: float = 0.3):
    img, label = ds[idx]
    noisy = (img + torch.rand_like(img) * noise_level).clamp(0,1)
    x_noisy = to_flat_784(noisy).to(device)
    out_img = model_forward_robust(model, x_noisy)
    f = plt.figure(figsize=(9,3))
    f.suptitle(f"Denoising (idx={idx}, label={label})", fontsize=10)
    ax1 = f.add_subplot(1,3,1); ax1.imshow(img.squeeze(0), cmap='gray'); ax1.set_title("Original"); ax1.axis('off')
    ax2 = f.add_subplot(1,3,2); ax2.imshow(noisy.squeeze(0), cmap='gray'); ax2.set_title("Noisy"); ax2.axis('off')
    ax3 = f.add_subplot(1,3,3); ax3.imshow(out_img.squeeze(0), cmap='gray'); ax3.set_title("Denoised"); ax3.axis('off')
    plt.tight_layout()
    plt.show()

def fig_interpolation(ds, model, device, idx_a: int, idx_b: int, steps: int = 8):
    if not (hasattr(model, "encode") and hasattr(model, "decode")):
        raise RuntimeError("Model must define encode() and decode() for interpolation step.")
    img_a, label_a = ds[idx_a]
    img_b, label_b = ds[idx_b]
    xa = to_flat_784(img_a).to(device)
    xb = to_flat_784(img_b).to(device)
    with torch.no_grad():
        za = model.encode(xa)
        zb = model.encode(xb)
        alphas = torch.linspace(0, 1, steps).to(device)
        decoded_imgs = []
        for alpha in alphas:
            z = (1 - alpha) * za + alpha * zb
            y = model.decode(z)
            if y.dim() == 2 and y.shape[1] == 784:
                y_img = y.view(1, 28, 28).cpu()
            elif y.dim() == 4 and y.shape[-2:] == (28, 28):
                y_img = y.squeeze(0).cpu()
            else:
                raise RuntimeError(f"Unexpected decode output shape: {tuple(y.shape)}")
            decoded_imgs.append(y_img.squeeze(0))

    f = plt.figure(figsize=(1.6*steps, 2))
    f.suptitle(f"Interpolation: idx {idx_a} (label {label_a}) → idx {idx_b} (label {label_b}), steps={steps}", fontsize=10)
    for i, y_img in enumerate(decoded_imgs):
        ax = f.add_subplot(1, steps, i+1)
        ax.imshow(y_img, cmap='gray')
        ax.set_title(f"{alphas[i].item():.2f}", fontsize=8)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

def main():
    ap = argparse.ArgumentParser(description="MNIST Autoencoder Visualization and Testing")
    ap.add_argument("-l", "--load", required=True, help="Path to trained weights (e.g., MLP.8.pth)")
    ap.add_argument("-d", "--data", default="./data/mnist", help="Path to MNIST data directory")
    ap.add_argument("-z", "--zdim", type=int, default=8, help="Latent bottleneck size")
    ap.add_argument("--noise", type=float, default=0.3, help="Noise level for denoising demos")
    args = ap.parse_args()

    model, device = load_model(args.load, z_dim=args.zdim)
    ds = load_dataset(args.data)

    # Reconstruction examples
    fig_reconstruction(ds, model, device, idx=123)
    fig_reconstruction(ds, model, device, idx=456)

    # Denoising examples
    fig_denoise(ds, model, device, idx=1, noise_level=args.noise)
    fig_denoise(ds, model, device, idx=789, noise_level=args.noise)

    # Interpolation example
    fig_interpolation(ds, model, device, idx_a=789, idx_b=456, steps=8)

if __name__ == "__main__":
    main()
