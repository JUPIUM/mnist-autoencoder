import torch
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

train_transform = transforms.Compose([transforms.ToTensor()])

train_set = MNIST('./data/mnist', train=True, download=True, transform=train_transform)

idx = int(input("Enter an index between 0 and 59999: "))
if idx < 0 or idx >= len(train_set.data):
    raise ValueError("Index out of range! Please enter a number between 0 and 59999.")

plt.imshow(train_set.data[idx], cmap='gray')
plt.title(f"Label: {train_set.targets[idx]}")
plt.show()