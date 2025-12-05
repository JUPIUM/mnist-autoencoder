# MNIST Autoencoder with MLP Architecture

A PyTorch implementation of a multi-layer perceptron (MLP) autoencoder for MNIST digit reconstruction, denoising, and latent space interpolation.

## Features

- **4-Layer MLP Architecture**: Encoder-decoder structure with configurable bottleneck
- **Image Reconstruction**: Reconstruct MNIST digits from compressed representations
- **Denoising**: Remove noise from corrupted images
- **Latent Space Interpolation**: Generate smooth transitions between digits in latent space
- **Visualization Tools**: Interactive scripts for exploring model capabilities

## Architecture

- Input: 784 (28×28 flattened MNIST images)
- Encoder: 784 → 392 → bottleneck (default: 8-32)
- Decoder: bottleneck → 392 → 784
- Activation: ReLU for hidden layers, Sigmoid for output

## Usage

### Training

```bash
python train.py -z 8 -e 30 -b 256 -s MLP.8.pth
```

### Reconstruction

```bash
python reconstruct.py
```

### Denoising

```bash
python denoise.py
```

### Interpolation

```bash
python interpolate.py
```

### Full Demo

```bash
python lab1.py --load MLP.8.pth --zdim 8
```

## Requirements

- PyTorch >= 1.12
- torchvision
- matplotlib
- numpy

