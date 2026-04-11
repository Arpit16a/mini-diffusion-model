# 🧠 Mini Diffusion Model from Scratch (PyTorch)

A step-by-step implementation of a **Diffusion-based Generative Model** built completely from scratch using PyTorch — with a focus on **understanding the core concepts, training pipeline, and generation process**.

---

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1p9KGglD2t3sCYcG9UMFmpOi8HZo5i1QM?usp=sharing)

---

## 📂 Project Structure
```
Mini_Diffusion_Model/
│── notebooks/
│── src/
│── requirements.txt
│── README.md
```

---

## 🚀 Project Overview

This project implements a simplified version of a **Denoising Diffusion Probabilistic Model (DDPM)**:

* Forward Process → Gradually adds noise to images
* Reverse Process → Learns to remove noise step-by-step
* Final Goal → Generate images starting from pure noise

---

## 🎯 Objectives

* Understand how diffusion models work internally
* Build everything from scratch (no high-level libraries)
* Train a model to predict noise
* Generate images from random noise

---

## 🧱 Tech Stack

* Python
* PyTorch
* Torchvision
* Matplotlib
* Google Colab

---

## 📊 Dataset

* **MNIST Dataset**
* Grayscale images (28x28)
* Normalized to range [-1, 1]

---

## ⚙️ Implementation Steps

### 1️⃣ Data Loading

* Loaded MNIST using PyTorch DataLoader
* Applied normalization
* Visualized samples

---

### 2️⃣ Forward Diffusion Process

* Added Gaussian noise progressively
* Used timestep `t` to control noise level

Mathematically:

```
x_t = √(α̂_t) * x₀ + √(1 - α̂_t) * noise
```

---

### 3️⃣ Model Architecture

Two versions implemented:

#### 🔹 Simple CNN (Baseline)

* Basic convolutional layers
* Used for initial understanding

#### 🔹 Mini U-Net (Improved)

* Encoder-Decoder structure
* Skip connections
* Better feature learning

---

### 4️⃣ Time Embedding

* Timestep `t` is passed as input
* Helps model understand **how much noise is present**

---

### 5️⃣ Training Pipeline (Core)

For each batch:

1. Sample random timestep `t`
2. Add noise to image → `x_t`
3. Model predicts noise
4. Compute loss (MSE)
5. Backpropagation

---

### 6️⃣ Reverse Diffusion (Sampling)

* Start from random Gaussian noise
* Iteratively remove noise
* Generate images step-by-step

---

## 📈 Training Details

* Loss Function: Mean Squared Error (MSE)
* Optimizer: Adam
* Learning Rate: `1e-4`
* Epochs: 30–100

---

## 🖼️ Results

### 🔹 Early Training

* Blurry, noisy patterns

### 🔹 Mid Training

* Digit-like structures appear

### 🔹 Later Training

* Recognizable MNIST digits

---

## 🧠 Key Learnings

* Diffusion models learn **noise, not images**
* Predicting noise is easier and more stable
* Timestep conditioning is crucial
* Reverse process must be step-by-step
* Training stability (LR, gradients) is very important

---

## ⚠️ Challenges Faced

* Training instability (loss spikes)
* Incorrect gradient clipping placement
* Weak timestep conditioning
* Model capacity limitations

---

## 🔧 Improvements Made

* Reduced learning rate for stability
* Added gradient clipping
* Implemented Mini U-Net
* Improved sampling process

---

## 🚀 Future Improvements

* Sinusoidal time embeddings
* Cosine noise schedule
* DDIM sampling (faster generation)
* Larger datasets (CIFAR-10)
* Better U-Net architecture

---

## 🎯 Final Outcome

✔ Built a working diffusion model from scratch
✔ Understood full training pipeline
✔ Generated images from pure noise
✔ Gained strong intuition of generative models

---

## 📌 How to Run

1. Open the notebook in Google Colab
2. Install dependencies:

```
pip install torch torchvision matplotlib tqdm
```

3. Run all cells sequentially
4. Train the model
5. Generate samples

---

## 🤝 Acknowledgment

This project was built as a **learning-first implementation** to deeply understand diffusion models.

---

## ⭐ If you found this useful

Give it a star ⭐ and feel free to fork!

---
