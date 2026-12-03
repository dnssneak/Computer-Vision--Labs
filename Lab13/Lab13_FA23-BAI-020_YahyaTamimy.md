# Lab 13 Report: Vision Transformer (ViT) vs. CNN
**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**

| Field | Details |
| :--- | :--- |
| **Course** | Deep Learning & Computer Vision Laboratory |
| **Student Name** | Muhammad Yahya Tamimy |
| **Registration Number** | `FA23-BAI-020` |
| **Personalization Digits** | $d_1 = 2$, $d_2 = 3$ *(Registration number ends in `0` $\rightarrow$ replace trailing `0` with `3` $\rightarrow$ `023`)* |
| **Personal Random Seed** | `random_seed` $= (2 \times 10) + 3 = 23$ |
| **Execution Environment** | Python 3.10 / PyTorch (Google Colab — CPU) |

## 1. Objective
To implement, train, and empirically compare a Convolutional Neural Network (`StandardCNN`) and a Vision Transformer (`MiniViT`) on a 4-class CIFAR-10 image classification task, and evaluate how each architecture responds when spatial structure is disrupted via $4 \times 4$ patch shuffling.

## 2. Dataset & Experimental Setup
- **Dataset Subset:** Balanced 4-class subset of CIFAR-10 (`Airplane`, `Automobile`, `Bird`, `Cat`) consisting of **2,000 training images** (500 per class) and **500 test images** (125 per class).
- **Preprocessing:** Standard CIFAR-10 channel normalization with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`.
- **Personal Seed & Reproducibility:** Global random seed fixed to `23` across Python `random`, NumPy, PyTorch, and DataLoader shuffling.
- **Training Protocol:** Both models were trained from scratch on the **original (unshuffled)** training set for **10 epochs** using `CrossEntropyLoss`, `Adam(lr=1e-3)`, and batch size `64`.
- **Controlled Evaluation:**
  - **Test Set 1 (Original):** 500 unshuffled CIFAR-10 test images.
  - **Test Set 2 (Patch-Shuffled):** Every $32 \times 32$ test image was partitioned into a $4 \times 4$ grid (16 spatial blocks of $8 \times 8$ pixels) and randomly permuted using a seeded generator (`seed = 23`).

## 3. Model Architectures & Parameter Breakdown

### Model A: `StandardCNN` (3-Layer CNN + Linear Head)
- **Block 1:** `Conv2d(3 → 16, kernel_size=3, padding=1)` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d(2)` ($32 \times 32 \rightarrow 16 \times 16$) — 448 params
- **Block 2:** `Conv2d(16 → 32, kernel_size=3, padding=1)` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d(2)` ($16 \times 16 \rightarrow 8 \times 8$) — 4,640 params
- **Block 3:** `Conv2d(32 → 64, kernel_size=3, padding=1)` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d(2)` ($8 \times 8 \rightarrow 4 \times 4$) — 18,496 params
- **Classifier Head:** `Flatten()` ($64 \times 4 \times 4 = 1024$) $\rightarrow$ `Linear(1024 → 4)` — 4,100 params
- **Total Trainable Parameters:** **27,684**

### Model B: `MiniViT` (4×4 Patches, $D = 32$, 2 Blocks, 2 Heads)
- **Patch Embedding:** `Conv2d(3 → 32, kernel_size=4, stride=4)` producing $8 \times 8 = 64$ non-overlapping patch tokens of dimension $D = 32$ — 1,568 params
- **Special & Positional Tokens:** Learnable `[CLS]` token `(1, 1, 32)` (32 params) + learnable positional embeddings `(1, 65, 32)` (2,080 params)
- **Transformer Encoder:** 2 `nn.TransformerEncoderLayer` blocks (`d_model=32`, `nhead=2`, `dim_feedforward=64`, `GELU`, `dropout=0.1`) — $2 \times 8,544 = 17,088$ params
- **Classifier Head:** `LayerNorm(32)` + `Linear(32 → 4)` applied to the `[CLS]` token — 196 params
- **Total Trainable Parameters:** **20,964**

## 4. Empirical Results Table
Results recorded from executing `Lab13_FA23_BAI_020_YahyaTamimy.ipynb` with `random_seed = 23` ($D = 32$ configuration matching the lab specification):

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
| :--- | :---: | :---: |
| Total Trainable Parameters | 27,684 | 20,964 |
| Training Time (10 Epochs, CPU) | 20.90 s | 29.39 s |
| Accuracy on Original Test Set (%) | 74.60% | 60.60% |
| Accuracy on Patch-Shuffled Test Set (%) | 47.20% | 61.00% |
| **Accuracy Drop ($\Delta\%$)** | **27.40%** | **-0.40%** |

## 5. Analysis & Discussion of Observed Results

### 5.1 Small-Data Regime Performance (Original Test Set)
On the unshuffled test set, **Model A (`StandardCNN`) achieved 74.60% accuracy**, outperforming **Model B (`MiniViT`) at 60.60%** by **14.00 percentage points**, while also training faster (`20.90 s` vs. `29.39 s` on CPU despite having slightly more parameters: `27,684` vs. `20,964`). This directly confirms the small-data inductive bias advantage of CNNs: built-in **locality** and **translation equivariance** allow the CNN to learn strong visual features from just 2,000 images in 10 epochs, whereas `MiniViT` must learn spatial relationships from scratch and converges more slowly.

### 5.2 Patch-Shuffling Robustness (Corrupted Test Set)
When evaluated on the $4 \times 4$ grid-shuffled test set:
- **Model A (`StandardCNN`)** dropped sharply by **27.40%** (from `74.60%` down to `47.20%`). Although $3 \times 3$ convolutions still detect local textures inside each $8 \times 8$ block, shuffling introduces artificial hard edges along all 16 block boundaries and scrambles the spatial layout of the $4 \times 4$ feature map fed into the position-sensitive `Linear(1024 → 4)` head.
- **Model B (`MiniViT`)** remained virtually unchanged, moving from `60.60%` to `61.00%` ($\Delta = -0.40\%$). Because each $8 \times 8$ shuffled block aligns cleanly with four intact $4 \times 4$ ViT patches, the exact same set of 64 patch tokens is preserved (only reordered). Under 10 epochs of low-data training, `MiniViT`'s learned positional embeddings (`self.pos_embed`) had not yet developed strong spatial dependence, causing the network to behave closely to a **permutation-invariant bag-of-patches** classifier driven by patch appearance rather than global geometry.

### 5.3 Compute Efficiency
Even with fewer parameters (`20,964` vs. `27,684`), `MiniViT` required **40.6% more training time** (`29.39 s` vs. `20.90 s`) due to the quadratic $O(N^2)$ pairwise self-attention computation across all 65 tokens (`[CLS]` + 64 patches) in both Transformer Encoder blocks.

## 6. Conclusion
The controlled experiment highlights the core trade-off between CNNs and Vision Transformers in low-data vision tasks. On 2,000 CIFAR-10 images, `StandardCNN` delivers markedly higher baseline accuracy (`74.60%` vs. `60.60%`) and faster CPU training (`20.90 s` vs. `29.39 s`) thanks to hard-coded spatial inductive biases. Under $4 \times 4$ grid shuffling, however, `StandardCNN` suffers a `27.40%` accuracy drop when spatial feature alignment is disrupted, whereas the under-converged `MiniViT` acts largely like a permutation-invariant set model and maintains `61.00%` accuracy.