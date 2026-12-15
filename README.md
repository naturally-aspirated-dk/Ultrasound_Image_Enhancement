# Ultrasound Image Enhancement using GANs

**Course:** AI in HealthCare (AIHC) Project  
**Author:** Debabrata Kalita (`B230899EP`)  
**Guide:** Dr. Ninitha  

---

## Overview

This project implements an unpaired image-to-image translation pipeline based on CycleGAN with a Class Feature Extractor (`CFEGenerator`) and VGG16 perceptual loss to enhance low-quality (LQ) ultrasound images into high-quality (HQ) images across five organ categories from the **USenhance23 Challenge** dataset.

---

## Project Structure

```text
Project/
├── checkpoints/                 # Saved generator weights (.pth)
│   ├── g_ab_ep0.pth
│   └── g_ab_ep10.pth
├── data/
│   ├── lq/                      # 364 low-quality ultrasound PNG images
│   └── train/                   # Paired-by-organ unpaired training pools (hq / lq)
│       ├── breast/              # 202 hq, 202 lq
│       ├── carotid/             # 286 hq, 286 lq
│       ├── kidney/              # 122 hq, 122 lq
│       ├── liver/               # 149 hq, 149 lq
│       └── thyroid/             # 291 hq, 291 lq
├── notebooks/
│   └── train.ipynb              # Data loading, model definitions, losses, and training loop
├── .gitignore
└── README.md
```

---

## Model & Training Details

- **Dataset (`USenhanceUnpairedDataset`)**: Loads grayscale (`L`) images resized to `256×256`, normalized to `[-1, 1]`, with random horizontal flipping (`BATCH_SIZE = 1`).
- **Generators (`G_AB`, `G_BA` — `CFEGenerator`)**:
  - Shallow feature extractor (`7×7` conv, 64 channels) maintaining `256×256` spatial resolution
  - Class Feature Extractor (`self.cfe`) module
  - 4 `ResidualBlock` enhancement layers
  - Final `Tanh` output layer
- **Discriminators (`D_A`, `D_B` — `PatchGANDiscriminator`)**: 4-layer strided convolutional PatchGAN discriminators with `InstanceNorm2d` and `LeakyReLU(0.2)`.
- **Loss Functions**:
  - Adversarial GAN Loss (`MSELoss`)
  - Cycle Consistency Loss (`L1Loss`, `lambda_cyc = 10.0`)
  - Identity Mapping Loss (`L1Loss`, `lambda_id = 5.0`)
  - VGG16 Perceptual Loss (`VGGPerceptualLoss`, `lambda_vgg = 2.0`)
- **Optimizer**: Adam (`lr = 0.0001`, `betas = (0.5, 0.999)`).
- **Checkpointing**: Saves `G_AB` weights to `checkpoints/` every 10 epochs.

---

## Getting Started

1. **Install dependencies**:
   ```bash
   pip install torch torchvision pillow matplotlib jupyter
   ```
2. **Launch Jupyter Notebook** from the project root or `notebooks/` directory:
   ```bash
   jupyter notebook notebooks/train.ipynb
   ```
3. Run the cells sequentially through Phase 1 (Dataset & DataLoader), Phase 2 (Generators, Discriminators & Optimizers), Phase 3 (Loss Functions), and Phase 4 (Training Loop).
