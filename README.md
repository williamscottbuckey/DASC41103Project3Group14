# Razorback Logo Image Classifier (Project 3 — Team 14)

Our team built a **Convolutional Neural Network (CNN)** from scratch to classify whether an image contains the **official Arkansas Razorback logo** or not.

The project includes:
- A custom 50-image dataset  
- A hand-built PyTorch CNN  
- Full training + validation loop  
- Hyperparameter tuning  
- Visualization-driven EDA  
- Final evaluation on the entire dataset  
- Reflection questions required for Step 3

---

## Project Overview

We created a **binary classifier**:

| Class | Meaning |
|-------|---------|
| **1** | Razorback Logo Present |
| **0** | Non-Razorback / Not the official logo |

Each image was manually collected and labeled using a filename scheme:
- Razorback-#.jpg  -> 1
- Non-Razorback-#.jpg -> 0

All images were resized to **500×500** and loaded through a custom PyTorch DataLoader.

---

## Model Architecture

We designed a small, efficient CNN inspired by standard classification pipelines:
- Conv2d(3 → 32) → ReLU → MaxPool
- Conv2d(32 → 64) → ReLU → MaxPool
- Conv2d(64 → 128) → ReLU → MaxPool
- Flatten
- Linear → ReLU → Dropout(0.5)
- Linear → Output(2)

This structure offered a strong balance between:
- Capacity to learn Razorback logo features  
- Avoiding excessive overfitting  
- Fast training on CPU/GPU  

A full architecture summary is included in `/figs/step2b_model_summary.png`.

---

## Visualizations & Figures

All project visualizations are stored in the `/figs/` directory.  
These include:

- **Dataset EDA**
  - `step2a_class_distribution.png`
  - `step2a_sample_images_grid.jpeg`
- **Model Architecture**
  - `step2b_model_summary.png`
- **Baseline Results**
  - Training/validation accuracy: `step2c_baseline_train_val_accuracy.png`
  - Training/validation loss: `step2c_baseline_train_val_loss.png`
- **Hyperparameter Tuning**
  - Best val accuracy by config: `step2d_hparam_best_val_acc.png`
  - Val accuracy per epoch: `step2d_hparam_val_acc_over_epochs.png`
- **Final Model Evaluation**
  - Validation confusion matrix: `step2e_final_confusion_matrix.png`
  - Validation ROC curve: `step2e_final_roc_curve.png`
  - Sample predictions: `step2e_val_samples_preds.png`
- **Full Dataset Evaluation**
  - Full confusion matrix: `step2e_full_confusion_matrix.png`
  - Class-wise accuracy: `step2e_full_class_accuracy.png`
  - ROC for full dataset: `step2e_full_roc_curve.png`

---

## 🏋️ Training & Evaluation

### **Baseline Performance**
The initial 14-epoch baseline model showed:
- Rising training accuracy  
- Fluctuating validation accuracy  
- Classic signs of **overfitting**

This motivated hyperparameter tuning.

### **Tuning Process**
We tested 4 configurations varying:
- Dropout (0.3–0.5)
- Learning rate (1e-3 → 1e-4)
- Weight decay (0 → 1e-4)

**Config C** produced the most stable and accurate results.

### **Final Model Results**

#### Validation Set (10 images)
- **Accuracy: 100%**
- **Perfect confusion matrix**
- AUC = **1.00**

#### Full Dataset (all 50 images)
- **Overall Accuracy: 98%**
- Only 1 misclassification  
- Razorback class accuracy: **100%**  
- Non-Razorback class accuracy: **95%**

---

## Step 3 — Reflection Questions

### **a. How we created the dataset & split**
We manually collected 50 images from online merchandise, home décor, apparel, and general product sources.  
Images were resized to 500×500 and labeled using filename conventions.  
An **80/20 split** produced unseen validation examples.

### **b. Why this architecture?**
We selected a 3-block CNN because:
- It’s simple, interpretable, and appropriate for a small dataset  
- Deep enough to learn logo-specific features  
- Shallow enough to avoid immediate overfitting  
- Dropout and weight decay integrate cleanly into this design

### **c. Monitoring & mitigating overfitting**
We used:
- Training/validation accuracy & loss curves  
- Dropout  
- Weight decay  
- Lower learning rates  
- Multiple hyperparameter configurations  

This helped stabilize validation performance and prevent memorization.

### **d. Future improvements**
We recommend:
- Increasing dataset size significantly  
- Adding data augmentation (rotation, color jitter, cropping)  
- Using transfer learning (e.g., ResNet-18)  
- Performing k-fold cross-validation  
- Building uncertainty thresholds or softmax confidence filters  

---
