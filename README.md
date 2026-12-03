# Computer Vision Coursework & Labs

This repository contains coursework, lab assignments, model benchmarks, and project implementations completed for the Computer Vision course.

---

## Course & Repository Overview

This repository serves as a centralized hub for all practical lab work, code implementations, performance evaluations, and research tasks associated with the Computer Vision course curriculum.

---

## Repository Structure

```
.
├── Lab 01/
│   ├── CV_Lab01_FA23_BAI_020_YahyaTamimy.ipynb  # PyTorch transfer learning & deep feature extraction
│   └── Task 01.md                                # Benchmark evaluation results & summary
├── Lab 02/
│   ├── README.md                                 # Lab 02 execution guide & setup instructions
│   ├── Task 02.md                               # Comprehensive report, tables & Q&A analysis
│   ├── CV_Lab02_FA23_BAI_020_YahyaTamimy.ipynb  # PyTorch spatial filtering & CNN benchmark code
│   ├── table1_transfer_learning_results.csv      # Fine-tuning benchmark results
│   ├── table2_classifier_results.csv             # Machine learning classifier results
│   └── table3_efficiency_results.csv             # Computational efficiency benchmark
├── Lab 03/
│   ├── CV_Lab03_FA23_BAI_020_YahyaTamimy (1).ipynb # PyTorch & OpenCV edge detection & benchmark notebook
│   ├── Lab03_Edge_Detection_Report.md             # Comprehensive report, parameter analysis & Q&A
│   ├── table2_canny_parameter_analysis.csv        # Average Canny edge detector parameter metrics
│   ├── table2_canny_parameter_analysis_per_image.csv # Detailed per-class Canny parameter metrics
│   ├── task3_canny_metrics_bar.png                # Quantitative Canny metric visualization
│   └── task3_canny_parameter_grid.png             # Visual comparison grid for Canny parameter tuning
├── Lab 04/
│   ├── Lab_Assignment1_Lab4.ipynb                 # Skin lesion boundary detection using Canny edge detection & filters
│   └── Lab-Assignment1.md                         # Detailed boundary detection report, parameter evaluation & Q&A analysis
├── Lab 05/
│   ├── CV_Lab05_FA23_BAI_020_YahyaTamimy.ipynb  # HOG feature extraction, parameter tuning & classifier benchmark notebook
│   ├── Lab05_Report.md                         # Comprehensive industrial defect detection report & Q&A
│   ├── Lab05_Report.pdf                        # Exported PDF report
│   └── Result-Plots/                           # Visualization plots (confusion matrices, HOG grids, robustness curves)
├── Lab 06 - LabAssignment2/
│   ├── LabAssignment2_FA23_BAI_020_YahyaTamimy.ipynb  # SIFT-based landmark recognition & image retrieval notebook
│   ├── landmark_database/                             # Reference image database (5 landmarks: Colosseum, Eiffel Tower, Great Wall, Statue of Liberty, Taj Mahal)
│   ├── query_images/                                  # Query images for retrieval testing (original, different viewpoint, unknown)
│   └── results/                                       # Output visualizations, descriptor database (.pkl), CSV evaluation metrics
├── Lab 07/
│   ├── Lab07_FA23_BAI_020_YahyaTamimy.ipynb  # GA-based HOG feature selection & SVM classification on PneumoniaMNIST
│   ├── Lab07-Report.md                        # Full report with methodology, tables, results & discussion
│   └── Images/                                # Visualizations: samples, HOG gradients, GA fitness curves, confusion matrices, feature maps
├── Lab 08 - Lab Mid/
│   ├── FA23_BAI_020_YahyaTamimy_LabMid.ipynb  # HOG vs SIFT (fixed grid) + LinearSVC on BloodMNIST, robustness tests
│   ├── FA23_BAI_020_YahyaTamimy_LabMid.md     # Exported report with code, outputs & answers (Q1–Q5)
│   └── Result-Images/                         # Sample grids, HOG pictures, SIFT keypoints, confusion matrices, robustness plot
├── Lab 09 - LabAssignment/
│   └── Draft_Paper(020).pdf                   # Research proposal: Calibrating NetLogo Traffic Model from YOLOv8 Tracks
├── Lab 10/
│   ├── RegressionTask_FA23_BAI_020_YahyaTamimy.ipynb  # Comparative implementation of 6 regression algorithms on Diabetes dataset
│   ├── Regression_Report_FA23_BAI_020_YahyaTamimy.md # Detailed experimental report with evaluations, comparisons & plots
│   └── figures/                                       # Scatter plots (actual vs. predicted for each model) & RMSE comparison chart
├── Lab11 - Student Week/
│   └── README.md                                      # Note: No lab session held due to Student Week
├── Lab12/
│   ├── Lab12_FA23_BAI_020_YahyaTamimy.ipynb           # CNN feature-map pipeline, parameter audit & critical analysis notebook
│   └── Lab-Report-Lab12.md                            # Comprehensive report covering 5x4 filter stages, CNN audit & Q1–Q5
└── Lab13/
    ├── Lab13_FA23_BAI_020_YahyaTamimy.ipynb           # Vision Transformer (MiniViT) vs. StandardCNN on CIFAR-10 & patch-shuffling
    └── Lab13_FA23-BAI-020_YahyaTamimy.md              # Lab 13 report: inductive bias, patch shuffling & self-attention dynamics
```

---

## Course Labs Summary

### Lab 01: Transfer Learning & Deep Feature Extraction Benchmark
* **Objective**: Evaluated pre-trained Convolutional Neural Network (CNN) architectures (AlexNet, VGG16, VGG19, ResNet18, ResNet50, ResNet101, DenseNet121, EfficientNet-B0) using fine-tuning transfer learning as well as deep feature extraction paired with machine learning classifiers (Logistic Regression, SVM, Random Forest, XGBoost, KNN, Decision Tree).
* **Key Findings**:
  * **Highest Overall Accuracy**: Logistic Regression trained on deep features extracted from the optimal CNN backbone achieved **67.50%** accuracy, outperforming end-to-end fine-tuned models.
  * **Top Fine-Tuned Backbones**: ResNet50 and ResNet101 achieved **66.25%** accuracy among end-to-end transfer learning models.
  * **Optimal Computational Efficiency**: EfficientNet-B0 achieved **61.25%** accuracy with only **4.01M** parameters and **0.41 GFLOPs**.

### Lab 02: Effect of Image Filtering on Skin-Lesion Classification
* **Objective**: Evaluated the impact of five spatial-domain image processing filters (Average, Gaussian, Median, Sharpening, Sobel Edge) on the top three pre-trained CNN backbones (ResNet50, ResNet101, DenseNet121) using the HAM10000 dataset.
* **Key Findings**:
  * **Baseline Dominance**: Unfiltered raw RGB images consistently achieved top performance across all backbones (**66.25%** accuracy, **93.28%** AUC).
  * **Filter Impact Hierarchy**: $\text{No Filter} > \text{Sharpening} > \text{Gaussian} > \text{Median} > \text{Average} > \text{Sobel Edge}$.
  * **Most Destructive Filter**: Sobel Edge filtering caused a severe performance drop ($\approx 21.00\%$ accuracy drop) due to total loss of color and texture features.
  * **Key Takeaway**: End-to-end CNNs learn optimal spatial features dynamically; applying classical spatial smoothing/filtering acts as an information bottleneck that degrades deep feature representation.

### Lab 03: Edge Detection Techniques and Their Impact on Classification Performance
* **Objective**: Evaluated seven classical edge detection operators (Sobel Gx/Gy/Magnitude, Prewitt, Laplacian, LoG, Canny), analyzed the impact of Gaussian and Salt-and-Pepper noise alongside restoration filtering (Gaussian & Median), performed parameter tuning on Canny edge detection, and benchmarked skin lesion classification performance using binary edge maps versus raw (Lab 01) and filtered (Lab 02) images across classical classifiers (SVM, Random Forest, KNN) and CNNs (ResNet50, EfficientNet-B0).
* **Key Findings**:
  * **Optimal Edge Detector**: Multi-stage Canny detector with balanced hysteresis thresholds ($\text{low}=50, \text{high}=150, 3 \times 3 \text{ kernel}$) produced thin, well-localized, connected contours while suppressing noise and interior texture.
  * **Noise Sensitivity & Restoration**: Second-order operators (Laplacian) exhibited severe noise sensitivity. Median filtering effectively restored impulse noise, whereas Gaussian filtering proved optimal for Gaussian noise.
  * **Performance Drop on Edge Maps**: Inputting binary edge maps reduced classification accuracy by **15% to 25%** across all models (e.g., SVM accuracy dropped from **71.25%** raw to **48.75%** edge; ResNet50 dropped from **67.50%** raw / **69.38%** filtered to **52.50%** edge).
  * **Key Takeaway**: Edge maps discard essential dermatoscopic cues (color variegation, melanin distribution, interior texture). Deep networks operating on raw or mildly filtered images remain superior for skin lesion classification.

### Lab 04: Skin Lesion Boundary Detection Using Canny Edge Detection
* **Objective**: Implemented end-to-end skin lesion boundary detection on the HAM10000 dataset using image pre-filtering (Average, Gaussian, Median), evaluated multiple Canny threshold settings (50–100, 100–200, 150–250), extracted lesion boundary contours, and calculated quantitative metrics (noise level $\sigma$, edge density %, edge precision, IoU vs. Otsu reference, lesion area, and perimeter).
* **Key Findings**:
  * **Canny Threshold Sensitivity**: Lower thresholds (50–100) performed best (mean score **0.048**) as higher thresholds (100–200, 150–250) yielded almost zero edge pixels due to soft, low-contrast lesion borders.
  * **Pre-filter & Edge Combination**: Average + Sobel achieved the top overall ranking for boundary detection (IoU **0.62**), followed by Gaussian + Sobel (IoU **0.63**), as adaptive Otsu thresholding effectively captured soft lesion boundaries compared to fixed Canny hysteresis thresholds.
  * **Noise Reduction**: Spatial smoothing reduced image noise level $\sigma$ from **1.00** (raw) down to **0.28** (Gaussian / Average) and **0.39** (Median).

### Lab 05: HOG-Based Industrial Defect Detection and Classification
* **Objective**: Developed a Histogram of Oriented Gradients (HOG) feature extraction and classical ML classification pipeline (SVM RBF/Linear, Random Forest, Logistic Regression) on the NEU steel surface defect database for industrial quality control (binary defect detection and 6-class defect classification). Evaluated HOG cell size and orientation parameter grids, model robustness under severe imaging perturbations (noise, blur, illumination changes, rotation), and data augmentation remedies.
* **Key Findings**:
  * **Optimal Binary Detection Model**: HOG (16x16 cell size, 12 orientations) paired with RBF-kernel SVM achieved an **F1-score of 0.8446**, **80.20% Accuracy**, and **0.8785 ROC-AUC** on test patches.
  * **Top 6-Class Multi-Class Classification**: RBF-SVM achieved **90.83% Accuracy** and **0.9081 Macro F1** on the 6-class defect categorization task.
  * **HOG Parameter Tuning**: Cell size 16x16 with 12 orientations provided optimal feature compression (432 dimensions) with higher performance compared to denser 4x4 cell grids (up to 10,800 dimensions).
  * **Robustness & Real-Time Latency**: Severe Gaussian noise caused significant degradation ($\Delta F1 = -0.2264$), while small rotations had negligible impact ($\Delta F1 \approx -0.0064$). Data augmentation recovered $+1.02\%$ F1 on perturbed data. Low CPU latency (**2.4 ms/patch**, **32 ms/full image**) enables real-time edge camera deployment.

### Lab 06 (Assignment 2): SIFT-Based Landmark Recognition & Image Retrieval
* **Objective**: Built a complete content-based image retrieval (CBIR) system using Scale-Invariant Feature Transform (SIFT) for local feature extraction, descriptor matching (BFMatcher with ratio test), and similarity ranking across a 5-class landmark database (Colosseum, Eiffel Tower, Great Wall of China, Statue of Liberty, Taj Mahal). Evaluated retrieval under geometric transformations (rotation, scaling, reduced resolution), viewpoint changes, and unknown/out-of-distribution queries.
* **Key Findings**:
  * **SIFT Descriptor Power**: SIFT keypoints robustly captured scale- and rotation-invariant features, enabling reliable matching even under significant viewpoint and photometric variations.
  * **Retrieval Ranking (Task 4)**: BFMatcher with Lowe's ratio test (threshold 0.75) produced correct top-1 landmark retrieval for the original query and different-viewpoint query, confirming strong descriptor generalization.
  * **Localization (Task 5)**: Homography-based geometric verification (RANSAC) successfully localized the query landmark within the database reference image by estimating the planar transformation between matched keypoint sets.
  * **Robustness Evaluation (Task 6)**: The SIFT pipeline maintained correct top-1 retrieval across rotation, resizing, and moderate resolution reduction, while confidently rejecting the unknown-landmark query (low inlier count below threshold).
  * **Leave-One-Out Evaluation**: Quantitative leave-one-out cross-validation across the landmark database confirmed consistent per-class retrieval performance, with results summarized in `leave_one_out_results.csv`.

### Lab 07: Improving HOG-Based Medical Image Classification Using a Genetic Algorithm
* **Objective**: Evaluated whether Genetic Algorithm (GA)-based feature selection can improve the classification performance of HOG features while reducing feature dimensionality on medical images. Applied HOG (9 orientations, 8×8 pixels/cell, 2×2 cells/block, L2-Hys normalisation → 8100 features) on PneumoniaMNIST chest X-rays (28×28 upscaled to 128×128), then used a binary-chromosome GA to select an optimal feature subset, and compared baseline HOG + RBF-SVM against GA-HOG + RBF-SVM.
* **Key Findings**:
  * **GA Did Not Improve Classification**: Every test metric was slightly lower after GA selection — Macro-F1 went from **82.05%** (baseline) to **81.62%** (GA-HOG), a two-image difference within sampling noise.
  * **Large Dimensionality Reduction**: GA-B reduced features from **8100 to 2530** (**68.8% fewer**), with the selected features spread evenly across all image regions.
  * **Inference Speedup**: Prediction time dropped from **9.62 ms/image** to **2.38 ms/image** (~**4× faster**), making GA-HOG attractive for deployment-time efficiency.
  * **Slower Training Pipeline**: Despite faster SVM training (305.8 s → 84.8 s), the GA search itself (782.9 s) made the total pipeline **2.7× slower** (335.5 s → 897.4 s).
  * **Validation vs. Test Gap**: Both models scored ~96% macro-F1 on validation but ~82% on test, primarily due to class distribution shift (10% normal in train vs. 37.5% normal in test) causing many normal scans to be misclassified as pneumonia.
  * **Key Takeaway**: GA-HOG is effective as a **compression method** (68.8% feature reduction, 4× faster inference) but did not act as an accuracy booster for this dataset and configuration.

### Lab 08 (Lab Mid): HOG vs SIFT on Blood-Cell Images
* **Objective**: Built two classical pipelines — **HOG + LinearSVC** and **fixed-grid SIFT + LinearSVC** — on four BloodMNIST classes (eosinophil, monocyte, neutrophil, platelet; 100/30/30 images per class for train/val/test, 64×64 → grayscale 128×128). Chose `C ∈ {0.1, 1, 10}` on validation only, then tested the frozen models on clean, **20°-rotated**, and **Gaussian-noise (σ = 0.05)** test sets.
* **Key Findings**:
  * **Feature Lengths**: HOG (8×8 cells, 9 orientations, 2×2 blocks) → **8100** features; SIFT on a fixed 4×4 grid (keypoint size 32) → 16 × 128 = **2048** features. Both hand calculations matched the code.
  * **Variable Keypoints Problem**: Standard SIFT detection gave **11–190** keypoints per image (mean **74.11**), which can't be fed to an SVM as a fixed-length vector. Placing keypoints on a fixed grid solved this.
  * **Validation Performance**: SIFT-grid + SVM (**82.50%** acc, **0.822** macro-F1) beat HOG + SVM (**76.67%** acc, **0.765** macro-F1), with C = 0.1 chosen for both.
  * **Robustness (Test Set)**:

    | Model | Clean | Rotated 20° | Noisy σ=0.05 |
    |---|---|---|---|
    | HOG + SVM | 68.33% | 65.83% | 56.67% |
    | SIFT + SVM | 75.00% | 59.17% | 74.17% |

  * **Rotation vs. Noise**: SIFT-grid lost the most accuracy under rotation (**−15.83 pts**) because keypoint angles were fixed at 0. HOG lost the most under noise (**−11.67 pts**), while SIFT barely changed under noise (**−0.83 pts**) thanks to Gaussian smoothing at the keypoint scale.
  * **Most Confused Classes**: Both models confused **eosinophil ↔ monocyte** the most (HOG: 13 errors, SIFT: 10). Converting to grayscale removes the orange-red granule colour that normally tells eosinophils apart.
  * **Key Takeaway**: Fixed-grid SIFT was more reliable overall (mean rotated/noisy accuracy **66.7%** vs **61.3%** for HOG). The prediction made before the experiment was only partly correct: it was right about noise and wrong about rotation.

---

### Lab 09 (Lab Assignment): From Pixels to Agents — Calibrating a Heterogeneous NetLogo Traffic Model from YOLOv8 Vehicle Tracks
* **Objective**: Formulated a research paper proposal developing an offline vision-to-simulation framework that connects monocular traffic camera video to a heterogeneous agent-based microscopic traffic simulation in NetLogo. The proposed pipeline leverages YOLOv8 detection, ByteTrack multi-object tracking, homography-based ground-plane projection, class-specific Intelligent Driver Model (IDM) calibration (cars, two-wheelers, heavy vehicles), and evaluates adaptive vs. fixed-time signal-control policies alongside perception-error propagation.
* **Key Components & Proposed Methodology**:
  * **Computer Vision Pipeline**: Utilizes YOLOv8 for vehicle detection and ByteTrack for robust temporal association across occlusions. Applies homography estimation from measured ground-control points (GCPs) to project bottom-center bounding-box coordinates to metric ground coordinates for trajectory, speed, arrival headway, and discharge headway extraction.
  * **Agent-Based Traffic Modeling**: Translates extracted class trajectories into a heterogeneous NetLogo simulation featuring three distinct vehicle classes (cars, two-wheelers, heavy vehicles) parameterized by class-specific IDM car-following parameters.
  * **Calibration & Validation Framework**: Compares class-aware calibration against homogeneous and class-mix-only baselines on held-out validation sets across queue lengths, discharge headways, and speed distributions.
  * **Signal Control & Perception Error Sensitivity**: Formulates comparative evaluation of fixed-time, vehicle-actuated, and queue-adaptive signal control, while explicitly quantifying the sensitivity of simulated delay and policy rankings against vision errors (detection misses, class confusion, and count bias).

### Lab 10: Comparative Implementation of Machine Learning Regression Algorithms
* **Objective**: Implemented and benchmarked six supervised regression algorithms (Linear Regression, Decision Tree Regression, Random Forest Regression, Neural Network Regression (MLPRegressor), XGBoost Regression, and K-Nearest Neighbors Regression) on the Diabetes regression dataset (sklearn.datasets.load_diabetes) predicting disease progression from Body Mass Index (BMI).
* **Key Methodology & Experimental Setup**:
  * **Dataset & Split**: Single input predictor (BMI, unscaled raw units) predicting disease progression score over a shared 80:20 train/test split (353 train, 89 test). Preprocessing (StandardScaler) was strictly fitted on training data only to prevent data leakage.
  * **Evaluation Metrics**: Comprehensive evaluation across Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and Coefficient of Determination (R²).
* **Key Findings & Performance Comparison**:

  | Rank (by RMSE) | Algorithm | MAE | MSE | RMSE | R² |
  |---:|---|---:|---:|---:|---:|
  | 1 | **XGBoost Regression** | 51.2092 | **3983.4308** | **63.1144** | **0.2481** |
  | 2 | **Linear Regression** | 52.2600 | 4061.8259 | 63.7325 | 0.2334 |
  | 3 | **Random Forest Regression** | 51.1834 | 4097.0918 | 64.0085 | 0.2267 |
  | 4 | **Decision Tree Regression** | 52.1313 | 4130.6680 | 64.2703 | 0.2204 |
  | 5 | **KNN Regression** | **50.7154** | 4166.4215 | 64.5478 | 0.2136 |
  | 6 | **Neural Network Regression** | 52.5289 | 4294.9432 | 65.5358 | 0.1894 |

  * **Optimal Model by RMSE**: XGBoost achieved top overall performance (RMSE **63.1144**, R² **0.2481**), closely followed by the baseline Linear Regression (RMSE **63.7325**).
  * **Optimal Model by MAE**: KNN Regression achieved the lowest average absolute deviation (MAE **50.7154**).
  * **Key Takeaway**: Non-linear tree ensembles and simple linear baselines performed closely on the single-predictor problem, while over-parameterized neural networks yielded the highest test error, illustrating that model complexity must align with data scale.

### Lab 11: Student Week
* **Note**: No lab session or practical assignment was held during Week 11 due to university **Student Week** activities.

### Lab 12: CNN Feature Visualization, Parameter Audit and Critical Analysis
* **Objective**: Built a transparent stage-by-stage CNN feature-extraction pipeline applying five 3×3 spatial kernels (Horizontal Edge, Vertical Edge, Sharpen, Gaussian Blur, Emboss) across four stages (Raw Convolution, ReLU, 2×2 Max Pooling, 2×2 Average Pooling), performed manual vs. Keras parameter audits on two CNN architectures, and investigated key architectural and training behaviors.
* **Key Findings**:
  * **ReLU Blackout & Filter Responses**: Zero-sum directional edge filters zeroed out roughly half of all pixels after ReLU (**46.1%** black for horizontal edge, **53.2%** for vertical edge), retaining only one polarity of each edge pair, whereas non-negative Gaussian blur remained nearly unchanged (**0.3%** black).
  * **Max vs. Average Pooling**: Max pooling preserved peak responses across thin edges and sharpened rims (**9.42%** strong pixels vs. **0.27%** with average pooling on the sharpen map), whereas average pooling better retained dark ink strokes on white backgrounds (**530** vs. **279** stroke pixels).
  * **Parameter Audit & Receptive Field**: Expanding kernels from 3×3 (**Model A: 710 params**) to 5×5 (**Model B: 1,750 params**) matched Keras `model.summary()` exactly and increased total parameters by **146.48%** (**173.33%** in conv layers). Replacing a 5×5 conv with two stacked 3×3 layers achieves the same 5×5 receptive field while saving **28%** of weights (`18C²` vs. `25C²`) and adding extra non-linearity.
  * **Commutativity & Filter Collapse**: Verified analytically and numerically that `ReLU(MaxPool(x)) = MaxPool(ReLU(x))` (allowing pooling first on 4× fewer elements), while demonstrating how identical initialization (cosine similarity **0.948**) or excessive learning rates (5/5 dead ReLU filters) cause filter redundancy—resolved via He initialization, lower learning rates, and Leaky ReLU (**100%** synthetic accuracy).

### Lab 13: Vision Transformer (ViT) vs. CNN — Inductive Bias, Patch Shuffling & Self-Attention Dynamics
* **Objective**: Implemented, trained from scratch, and compared a 3-layer Convolutional Neural Network (`StandardCNN`, **27,684** params) and a Vision Transformer (`MiniViT`, **20,964** params) on a balanced 4-class CIFAR-10 subset (`Airplane`, `Automobile`, `Bird`, `Cat`; 2,000 train / 500 test images, `seed = 23`, 10 epochs) to evaluate small-data inductive bias and robustness under $4 \times 4$ spatial patch shuffling.
* **Key Findings**:

  | Evaluation Metric / Condition | StandardCNN (Model A) | MiniViT (Model B) |
  |---|---:|---:|
  | Total Trainable Parameters | 27,684 | 20,964 |
  | Training Time (10 Epochs, CPU) | 20.90 s | 29.39 s |
  | Original Test Accuracy | **74.60%** | 60.60% |
  | Patch-Shuffled Test Accuracy | 47.20% | **61.00%** |
  | Accuracy Drop ($\Delta\%$) | **27.40%** | **-0.40%** |

  * **Small-Data Inductive Bias**: `StandardCNN` outperformed `MiniViT` by **14.00 percentage points** on the original test set (**74.60%** vs. **60.60%**) and trained faster on CPU (**20.90 s** vs. **29.39 s**), demonstrating the advantage of built-in locality and translation equivariance in low-data regimes.
  * **Patch-Shuffling Robustness**: `StandardCNN` suffered a sharp **27.40%** accuracy drop under $4 \times 4$ grid shuffling due to disrupted spatial feature alignment, whereas `MiniViT` remained virtually unchanged (**60.60%** → **61.00%**), behaving like a permutation-invariant bag-of-patches classifier when positional embeddings are under-converged.
  * **Compute Efficiency**: Despite having fewer parameters, `MiniViT` required **40.6%** more CPU training time due to $O(N^2)$ pairwise self-attention across 65 tokens (`[CLS]` + 64 patches).

---

## Author Information

* **Student Name**: Muhammad Yahya
* **Registration Number**: FA23-BAI-020
* **Course**: Computer Vision

