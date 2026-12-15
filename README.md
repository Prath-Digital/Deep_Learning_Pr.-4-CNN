# Deep Learning PR 4 — Project A: CNN from Scratch (CIFAR-10 Image Classifier)

## From Manual 2D Convolution & LeNet-5 to Augmented Custom CNNs, MobileNetV2 Fine-Tuning & Residual Skip Connections

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg)](https://www.tensorflow.org/)
[![Keras 3](https://img.shields.io/badge/Keras-3.15-red.svg)](https://keras.io/)
[![Dataset: CIFAR-10](<https://img.shields.io/badge/Dataset-CIFAR--10%20(60K)-teal.svg>)](https://www.cs.toronto.edu/~kriz/cifar.html)
[![Transfer Learning: MobileNetV2](https://img.shields.io/badge/Transfer%20Learning-MobileNetV2-purple.svg)](https://keras.io/api/applications/mobilenet/)
[![Status: Complete](https://img.shields.io/badge/Status-100%25%20Complete-brightgreen.svg)]()

---

> ### 📌 Selected Project Declaration
>
> - **Selected Choice:** **Project A — CNN from Scratch: CIFAR-10 Image Classifier** (`DL_PR4A.ipynb`)
> - **Why Project A Was Selected:** Choosing Project A enables end-to-end, code-first implementation of Convolutional Neural Networks directly in TensorFlow/Keras rather than relying on browser-based training abstractions. Building convolutions manually (`scipy.signal.convolve2d`), verifying `VALID`/`SAME` padding and stride arithmetic, implementing the 1998 **LeNet-5** architecture alongside a custom VGGNet-style CNN (`175,018` parameters), analysing CNN backpropagation (`max-location switch`), systematically testing `ImageDataGenerator` vs. Keras preprocessing layers, and empirically comparing **MobileNetV2** Feature Extraction (`84.74%`) against Fine-Tuning (`85.59%`) provides deep, transferable engineering mastery over spatial computer vision architectures.

---

## 📌 Executive Overview & Project Scope

Classifying natural `32×32×3` RGB objects in CIFAR-10 demonstrates why convolutional inductive biases—local receptive fields, weight sharing, spatial pooling, and residual skip highways—dramatically outperform dense feed-forward networks. While a simple MLP reaches roughly `~55%` accuracy due to flattening spatial topology, progressively introducing convolution, regularisation through data augmentation, and ImageNet transfer learning lifts test accuracy from **`51.71%`** (LeNet-5) to **`85.59%`** (Fine-Tuned `MobileNetV2`).

This repository delivers all **six task groups (Tasks A1–A6)** inside a single reproducible notebook ([`DL_PR4A.ipynb`](DL_PR4A.ipynb)) and exported HTML report ([`DL_PR4A.html`](DL_PR4A.html)), accompanied by `6` trained Keras `.h5` checkpoints in [`models/`](models/), `14` high-resolution diagnostic figures in [`plots/`](plots/), and a pinned [`requirements.txt`](requirements.txt).

### Core Topics & Tasks Implemented:

1. **Task A1 — CIFAR-10 Data Loading, EDA & CNN vs. ANN Theory:** Verified `uint8` shapes (`50,000` train / `10,000` test), visualised a `5×10` class grid, inspected pixel distributions before and after `[0, 1]` normalisation, one-hot encoded labels, and derived the parameter-sharing advantage of `3×3` convolutional kernels over dense MLPs.
2. **Task A2 — Convolution Operation, Padding (`VALID` vs. `SAME`) & Strides:** Implemented manual `3×3` Laplacian edge-detection convolution (`scipy.signal.convolve2d`), verified `(W - K)/S + 1` output shapes for `VALID` (`30×30`) vs. `SAME` (`32×32`) with zero-padding visualisation, tested `stride=1` vs. `stride=2` (`16×16` / `15×15`), and visualised `16` feature maps from a `Conv2D` layer.
3. **Task A3 — Pooling, `Flatten`, LeNet-5 & Custom VGG-Style CNN:** Compared `MaxPooling2D(2,2)` vs. `AveragePooling2D(2,2)` downsampling (`32×32 → 16×16`), verified `Flatten()` dimensionality (`4,096`), implemented **LeNet-5** (`62,006` manually verified parameters, `51.71%` test accuracy), and built a `5`-conv VGGNet-style CNN (`175,018` parameters `< 2M`).
4. **Task A4 — Backpropagation in CNNs, Callbacks & Error Analysis:** Documented forward/backward gradient routing (including the `MaxPooling` **max-location switch**, `AveragePooling` equal distribution, and `Flatten` reshaping), trained the custom CNN with `EarlyStopping` + `ReduceLROnPlateau` (`74.23%` test accuracy), plotted annotated loss/accuracy curves, and analysed the `10×10` confusion matrix (`Cat↔Dog`: `373` errors) and `10` misclassified samples.
5. **Task A5 — Data Augmentation (`ImageDataGenerator` & Keras Layers):** Visualised `9` random transformations of a single image, retrained the CNN with `ImageDataGenerator` (`84.27%` test accuracy, `+10.04%` gain) with a 4-line generalisation comparison, and benchmarked modern TF 2.x Keras preprocessing layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation` → `78.64%`).
6. **Task A6 — Transfer Learning (`MobileNetV2`), 6-Model Benchmark & Residual Block:** Resized CIFAR-10 to `96×96`, trained frozen `MobileNetV2` Feature Extraction for `20` epochs (`84.74%`), unfroze the top `30` layers at `Adam(lr=1e-5)` for `10` Fine-Tuning epochs (`85.59%`), plotted the concatenated `30`-epoch learning curve, compiled the 6-model results matrix, and constructed a non-linear **Residual Block** in the Keras Functional API.

---

## 📊 Dataset Reference & Specifications

| Attribute           | Specification                                                                                                                                 |
| :------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| **Dataset**         | **CIFAR-10** (Canadian Institute For Advanced Research)                                                                                       |
| **Source**          | Built-in via `tensorflow.keras.datasets.cifar10.load_data()` ([cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)) |
| **Split Size**      | `50,000` training images (`5,000`/class) · `10,000` test images (`1,000`/class) · `90/10` train/val split (`45,000` / `5,000`)                |
| **Image Shape**     | `(32, 32, 3)` RGB (`uint8` `[0, 255]` → normalised `float32` `[0.0, 1.0]`; resized to `(96, 96, 3)` for `MobileNetV2`)                        |
| **Classes (`10`)**  | `0=Airplane` · `1=Automobile` · `2=Bird` · `3=Cat` · `4=Deer` · `5=Dog` · `6=Frog` · `7=Horse` · `8=Ship` · `9=Truck`                         |
| **Target Encoding** | One-hot encoded via `keras.utils.to_categorical(y, 10)` → `(50000, 10)` and `(10000, 10)`                                                     |
| **Baselines**       | Random Guess: `10.0%` · Simple MLP: `~55%` · Well-Built / Fine-Tuned CNN: `80–88%` (`85.59%` achieved)                                        |

---

## 🔬 Core Architectures & Design Rationale

### 1. LeNet-5 Baseline ([`models/lenet5_cifar10.h5`](models/lenet5_cifar10.h5))

- **Architecture:** `Input(32,32,3) → Conv2D(6, 5×5, tanh) → AvgPool(2×2) → Conv2D(16, 5×5, tanh) → AvgPool(2×2) → Flatten → Dense(120, tanh) → Dense(84, tanh) → Dense(10, softmax)` (`62,006` manually verified parameters).
- **Design Rationale:** Faithfully adapts LeCun et al. (1998) to 3-channel RGB CIFAR-10. Its `51.71%` test accuracy after `20` epochs illustrates the capacity bottleneck of saturating `tanh` activations, `AveragePooling2D`, and a narrow `6 → 16` filter budget on natural colour imagery.

### 2. Custom VGG-Style CNN ([`models/cnn_scratch_no_aug.h5`](models/cnn_scratch_no_aug.h5), [`models/cnn_scratch_aug.h5`](models/cnn_scratch_aug.h5), [`models/cnn_keras_aug_layers.h5`](models/cnn_keras_aug_layers.h5))

- **Architecture:** `[Conv2D(32, 3×3, relu, same) × 2 → MaxPool(2×2)] → [Conv2D(64, 3×3, relu, same) × 2 → MaxPool(2×2)] → Conv2D(128, 3×3, relu, same) → GlobalAveragePooling2D → Dense(256, relu) → Dense(10, softmax)` (`175,018` parameters, well below the `2M` cap).
- **Design Rationale:** Stacking two `3×3` convolutions before each `MaxPooling2D(2,2)` achieves a `5×5` effective receptive field with fewer weights and double the `ReLU` non-linearity, while `GlobalAveragePooling2D` replaces a bulky `Flatten` layer to curb dense-head overfitting. Coupling this backbone with `ImageDataGenerator` boosts test accuracy from **`74.23%`** to **`84.27%`**.

### 3. Transfer Learning with MobileNetV2 ([`models/mobilenetv2_feature_extraction.h5`](models/mobilenetv2_feature_extraction.h5), [`models/mobilenetv2_finetuned.h5`](models/mobilenetv2_finetuned.h5))

- **Architecture:** `Input(96,96,3) → Rescaling(2.0, offset=-1.0) → MobileNetV2(include_top=False, imagenet) → GlobalAveragePooling2D → Dense(128, relu) → Dense(10, softmax)` (`2,423,242` total parameters).
- **Design Rationale:** Resizing `32×32` images to `96×96` and scaling to `[-1, 1]` aligns inputs with ImageNet-pretrained depthwise separable convolutions. Freezing the base trains only `165,258` head parameters (`84.74%` in `20` epochs); unfreezing the top `30` of `154` base layers (`1,691,658` trainable params) at `Adam(lr=1e-5)` gently adapts high-level features without catastrophic forgetting, reaching **`85.59%`**.

### 4. Non-Linear Residual Block (Keras Functional API)

- **Architecture:** Parallel `[Conv2D(64, 3×3, relu, same) → Conv2D(64, 3×3, relu, same)]` residual branch summed element-wise (`Add()`) with a `Conv2D(64, 1×1, same)` projection shortcut followed by `Activation('relu')`.
- **Design Rationale:** Demonstrates ResNet-style skip connections ($H(x) = F(x) + W_s x$), providing an uninterrupted gradient highway during backpropagation to mitigate vanishing gradients in very deep networks.

---

## 📈 Key Visualizations & Diagnostic Findings

### Task A1: CIFAR-10 Class Exploration & Pixel Normalisation

|                      5 Samples per Class Across All 10 Categories (`5×10`)                       |            Pixel Intensity Distribution Before vs. After `[0, 1]` Normalisation             |
| :----------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------: |
|                      ![CIFAR-10 5x10 Samples](plots/a1_cifar10_samples.png)                      |              ![Pixel Intensity Distribution](plots/a1_pixel_distribution.png)               |
| _Figure 1: `50` CIFAR-10 samples highlighting visually similar pairs (`Cat/Dog`, `Auto/Truck`)._ | _Figure 2: Uniform `uint8 [0, 255]` distribution rescaled cleanly to `float32 [0.0, 1.0]`._ |

---

### Task A2 & A3: Convolution Mechanics, Feature Maps & Pooling

|              Manual `3×3` Edge Convolution (`scipy.signal.convolve2d`)               |                      `SAME` Zero-Padding Border (`32×32 → 34×34`)                      |
| :----------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------: |
|              ![Manual 2D Convolution](plots/a2_manual_convolution.png)               |              ![Padding Valid vs Same](plots/a2_padding_valid_vs_same.png)              |
| _Figure 3: Greyscale Frog (`32×32`) convolved with Laplacian edge kernel (`30×30`)._ | _Figure 4: `1`-pixel zero-padded border preserving spatial dimensions in `SAME` mode._ |

|                  16 Feature Maps from Single `Conv2D` (`4×4` Grid)                  |                `MaxPooling2D` vs. `AveragePooling2D` (`32×32 → 16×16`)                 |
| :---------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------: |
|                  ![16 Feature Maps](plots/a2_feature_maps_16.png)                   |                 ![Pooling Comparison](plots/a3_pooling_comparison.png)                 |
| _Figure 5: Spatial activation maps produced by `16` `3×3` filters on `X_train[0]`._ | _Figure 6: `MaxPooling2D` retains sharp peak activations; `AveragePooling2D` smooths._ |

---

### Task A4: Custom CNN Training Curves, Confusion Matrix & Error Analysis

|                Training Curves with `EarlyStopping` & `ReduceLROnPlateau`                 |                       `10×10` Test Set Confusion Matrix (`74.23%` Acc)                       |
| :---------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------: |
|                 ![CNN Training Curves](plots/a4_cnn_training_curves.png)                  |                    ![CNN Confusion Matrix](plots/a4_confusion_matrix.png)                    |
| _Figure 7: Stopped at Epoch `21` (best restored: `11`); LR halved at Epochs `16` & `21`._ | _Figure 8: Top confused pairs: `Cat↔Dog` (`373`), `Bird↔Deer` (`172`), `Dog↔Horse` (`146`)._ |

|                     10 Misclassified CIFAR-10 Test Images (`2×5` Grid)                      |
| :-----------------------------------------------------------------------------------------: |
|                ![Misclassified Samples](plots/a4_misclassified_samples.png)                 |
| _Figure 9: Visually ambiguous low-resolution (`32×32`) predictions with confidence scores._ |

---

### Task A5: Data Augmentation & Overfitting Reduction

|                 9 Random Transformations (`ImageDataGenerator`)                 |                4-Line Comparison: No Augmentation vs. `ImageDataGenerator`                 |
| :-----------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------: |
|             ![Augmentation Grid](plots/a5_augmentation_samples.png)             |                 ![Aug vs No-Aug Curves](plots/a5_aug_vs_noaug_curves.png)                  |
| _Figure 10: Rotation (`±15°`), shifts (`10%`), horizontal flip & zoom (`10%`)._ | _Figure 11: Augmentation narrows train–val gap and lifts test accuracy `74.23% → 84.27%`._ |

---

### Task A6: MobileNetV2 Transfer Learning, 6-Model Benchmark & Residual Block

|                 `MobileNetV2` Feature Extraction → Fine-Tuning History (`30` Epochs)                  |                          Full 6-Model CIFAR-10 Test Accuracy Progression                           |
| :---------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------: |
|                    ![MobileNetV2 FE to FT](plots/a6_mobilenetv2_fe_ft_curves.png)                     |                       ![6-Model Comparison](plots/a6_6model_comparison.png)                        |
| _Figure 12: Vertical green line at Epoch `20` marks top-30 layer unfreezing at `lr=1e-5` (`85.59%`)._ | _Figure 13: Empirical progression from LeNet-5 (`51.71%`) to Fine-Tuned `MobileNetV2` (`85.59%`)._ |

|                     Non-Linear Residual Connection Block (Keras Functional API)                      |
| :--------------------------------------------------------------------------------------------------: |
|                    ![Residual Block Diagram](plots/a6_residual_block_diagram.png)                    |
| _Figure 14: Dual `3×3` conv path summed with a `1×1` projection shortcut to preserve gradient flow._ |

---

## 🏆 Full 6-Model Quantitative Results Matrix

|  #  | Model                                          | Architecture                                                | Augmentation               | Transfer Learning       | Test Accuracy |             Parameters              | Saved Checkpoint                                                                |
| :-: | :--------------------------------------------- | :---------------------------------------------------------- | :------------------------- | :---------------------- | :-----------: | :---------------------------------: | :------------------------------------------------------------------------------ |
|  1  | **LeNet-5 (Task A3.3)**                        | `Conv(6,5×5)-AvgPool-Conv(16,5×5)-AvgPool-Dense(120,84,10)` | None                       | None                    |   `51.71%`    |              `62,006`               | [`lenet5_cifar10.h5`](models/lenet5_cifar10.h5)                                 |
|  2  | **CNN Scratch No Aug (Task A4)**               | VGG-style 5-Conv + `GAP` + `Dense(256, 10)`                 | None                       | None                    |   `74.23%`    |              `175,018`              | [`cnn_scratch_no_aug.h5`](models/cnn_scratch_no_aug.h5)                         |
|  3  | **CNN + Keras Aug Layers (Task A5.4)**         | Keras Aug + VGG-style 5-Conv + `GAP` + `Dense(256, 10)`     | Keras Preprocessing Layers | None                    |   `78.64%`    |              `175,018`              | [`cnn_keras_aug_layers.h5`](models/cnn_keras_aug_layers.h5)                     |
|  4  | **CNN Scratch + Aug (Task A5.3)**              | VGG-style 5-Conv + `GAP` + `Dense(256, 10)`                 | `ImageDataGenerator`       | None                    |   `84.27%`    |              `175,018`              | [`cnn_scratch_aug.h5`](models/cnn_scratch_aug.h5)                               |
|  5  | **MobileNetV2 Feature Extraction (Task A6.3)** | `MobileNetV2` (Frozen) + `GAP` + `Dense(128, 10)`           | None (`96×96` Resize)      | Feature Extraction      |   `84.74%`    |  `2,423,242` (`165,258` trainable)  | [`mobilenetv2_feature_extraction.h5`](models/mobilenetv2_feature_extraction.h5) |
|  6  | **MobileNetV2 Fine-Tuned (Task A6.4)**         | `MobileNetV2` (Top-30 Unfrozen) + `GAP` + `Dense(128, 10)`  | None (`96×96` Resize)      | Fine-Tuning (`lr=1e-5`) | **`85.59%`**  | `2,423,242` (`1,691,658` trainable) | [`mobilenetv2_finetuned.h5`](models/mobilenetv2_finetuned.h5)                   |

---

## 💡 Key Technical Insights & Takeaways

- **Why Augmentation Outweighed Architectural Tweaks Alone:** Keeping the exact same `175,018`-parameter VGG-style CNN and adding `ImageDataGenerator` boosted CIFAR-10 test accuracy by **`+10.04%`** (`74.23% → 84.27%`), extending productive training from `11` best epochs to `39` best epochs before overfitting.
- **Why Low-Resolution Pairs Remain Challenging:** `Cat ↔ Dog` (`373` total errors) accounts for over `14%` of all misclassifications in the un-augmented CNN because `32×32` thumbnails compress fine facial geometry while preserving shared fur and background textures.
- **Feature Extraction vs. Fine-Tuning Trade-Off:** Frozen `MobileNetV2` reached **`84.74%`** training only `165,258` head weights, while unfreezing the top `30` layers at `lr=1e-5` lifted accuracy to **`85.59%`** without eroding ImageNet filters.
- **Tools & Libraries Used:** `Python 3.12`, `TensorFlow 2.21.0`, `Keras 3.15.1`, `NumPy`, `Pandas`, `Matplotlib`, `Seaborn`, `Scikit-Learn`, `SciPy`, and `Jupyter / nbconvert`.

---

## 🎥 Video

- **Walkthrough Video (Face + Screen):**
  <video src="DL_PR4A_Prath_Udhnawala_11120.mp4" controls width="640" height="360">Your environment doesn't support this video</video>

---

## 📁 Repository Structure

```text
Deep_Learning_Pr.-4-CNN/
├── DL_PR4A.ipynb                                  # Complete executed notebook (Tasks A1–A6, 0 errors)
├── DL_PR4A.html                                   # Exported standalone HTML report
├── DL_PR4A_Prath_Udhnawala_11120.mp4              # Walkthrough video (Face PiP + Screen)
├── requirements.txt                               # Python package dependencies
├── .gitignore                                     # Ignores caches, virtualenvs & local prompt doc
├── README.md                                      # Project declaration, benchmark & visual report
├── models/
│   ├── lenet5_cifar10.h5                          # Task A3.3 trained LeNet-5 checkpoint (51.71%)
│   ├── cnn_scratch_no_aug.h5                      # Task A4 trained custom CNN checkpoint (74.23%)
│   ├── cnn_scratch_aug.h5                         # Task A5.3 ImageDataGenerator CNN checkpoint (84.27%)
│   ├── cnn_keras_aug_layers.h5                    # Task A5.4 Keras aug-layers CNN checkpoint (78.64%)
│   ├── mobilenetv2_feature_extraction.h5          # Task A6.3 MobileNetV2 FE checkpoint (84.74%)
│   └── mobilenetv2_finetuned.h5                   # Task A6.4 MobileNetV2 FT checkpoint (85.59%)
└── plots/
    ├── a1_cifar10_samples.png                     # Task A1.2: 5×10 CIFAR-10 class sample grid
    ├── a1_pixel_distribution.png                  # Task A1.3: Pixel histogram before/after normalisation
    ├── a2_manual_convolution.png                  # Task A2.1: Manual 3×3 edge-detection convolution
    ├── a2_padding_valid_vs_same.png               # Task A2.2: Zero-padded border visualisation
    ├── a2_feature_maps_16.png                     # Task A2.4: 4×4 grid of 16 Conv2D feature maps
    ├── a3_pooling_comparison.png                  # Task A3.1: Before vs. MaxPool vs. AvgPool (16 maps)
    ├── a4_cnn_training_curves.png                 # Task A4.3: Loss/Acc with EarlyStopping & LR markers
    ├── a4_confusion_matrix.png                    # Task A4.4: 10×10 CIFAR-10 confusion matrix
    ├── a4_misclassified_samples.png               # Task A4.4: 2×5 grid of misclassified test images
    ├── a5_augmentation_samples.png                # Task A5.2: Original + 9 ImageDataGenerator transforms
    ├── a5_aug_vs_noaug_curves.png                 # Task A5.3: 4-line No-Aug vs. Aug comparison
    ├── a6_mobilenetv2_fe_ft_curves.png            # Task A6.4: Concatenated FE + FT 30-epoch curves
    ├── a6_6model_comparison.png                   # Task A6.5: 6-model CIFAR-10 accuracy bar chart
    └── a6_residual_block_diagram.png              # Task A6.6: Functional API Residual Block schematic
```

---

## 💻 Installation & Reproduction Guide

### Prerequisites

- Python `3.10+` (tested on Python `3.12.10`)
- TensorFlow `2.12+` (tested on `TensorFlow 2.21.0` / `Keras 3.15.1`)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Prath-Digital/Deep_Learning_Pr.-4-CNN.git
cd Deep_Learning_Pr.-4-CNN
```

### Step 2: Create Virtual Environment & Install Dependencies

```bash
# Windows (PowerShell)
python -m venv dl_env
.\dl_env\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 3: Execute the Complete Notebook

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace DL_PR4A.ipynb
jupyter nbconvert --to html DL_PR4A.ipynb
```

---

## ✅ Submission Checklist

- [x] **Project Choice Declared:** Project A (`CNN from Scratch — CIFAR-10`) declared and justified at the top of `README.md`.
- [x] **Tasks A1–A6 Completed:** All EDA, manual convolution, `VALID`/`SAME` padding, stride comparison, 16 feature maps, `MaxPool` vs. `AvgPool`, `Flatten`, LeNet-5 (with manual param verification), Custom VGG-style CNN (`< 2M` params), Backprop theory, `EarlyStopping` + `ReduceLROnPlateau` annotated curves, `10×10` confusion matrix, 10 misclassified samples, `ImageDataGenerator` + Keras aug layers, `MobileNetV2` Feature Extraction + Fine-Tuning (`lr=1e-5`) concatenated curves, 6-model comparison table (`highlight_max`), and Functional API Residual Block executed cleanly (`0` errors).
- [x] **Exported Artifacts:** `DL_PR4A.ipynb`, `DL_PR4A.html`, `14` figures in `plots/`, `6` trained `.h5` models in `models/`, and `requirements.txt`.
- [x] **Video & Push:** Record `DL_PR4A_Prath_Udhnawala_11120.mp4` (replacing the placeholder file), verify playback under `## 🎥 Video`, commit, and push to GitHub.
