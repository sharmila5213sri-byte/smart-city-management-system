# Few-Shot Learning for Rare Disease Detection

## 📌 Project Overview
Deep learning models generally require large labeled datasets for training. However, **rare diseases** often have very limited labeled medical images, making traditional supervised learning ineffective. 

This project develops a **Few-Shot Learning (FSL)** framework designed to detect diseases using only a small number of labeled examples. By simulating real-world scarcity (5-shot, 10-shot, and 20-shot scenarios), we demonstrate how **Meta-Learning** can bridge the gap in medical diagnostics.

---

## 🛠️ Technology Stack
- **Core Framework**: PyTorch
- **Meta-Learning Algorithm**: Prototypical Networks (ProtoNets)
- **Feature Extractor**: ResNet18 (Deep Residual Learning)
- **Data Engine**: Episodic Training Strategy
- **Visualization**: Streamlit Interactive Dashboard

---

## 🔬 Core Methodology
### 1. Prototypical Networks
Instead of standard classification, the model learns a metric space where images are mapped to embeddings. For each class, a **prototype** (mean vector) is calculated from the support set. New images are classified by finding the nearest prototype using Euclidean distance.

### 2. Episodic Training
The model is trained in "episodes" that mimic the test-time challenge. Each episode consists of:
- **Support Set**: A few labeled images (e.g., 5 images) used to define the class prototypes.
- **Query Set**: Unlabeled images used to test the model and calculate loss.

### 3. Baseline Comparison
We compare our Proposed Approach against:
- **Standard CNN**: Trained from scratch on the limited data.
- **Transfer Learning**: Pre-trained ResNet18 fine-tuned on the medical images.

---

## 📊 Output Screenshots
Below are the results from the interactive dashboard, demonstrating the model's performance and the live analysis feature.

### 1. Dashboard Overview
![Dashboard Overview](1.png)
*The main metrics show Prototypical Networks achieving high accuracy even with minimal data.*

### 2. Performance Trends
![Performance Trends](2.png)
*Comparison chart showing how accuracy improves as the number of samples per class increases.*

### 3. Live Medical Analysis
![Live Analysis](3.png)
*The system verifies the X-ray profile and provides a clinical prediction.*

### 4. Result Verification
![Result Detail](4.png)
*Detailed confidence scores and validation messages for each scan.*

---

## 🚀 How to Run
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Train & Evaluate**:
   ```bash
   python run_experiments.py
   ```
3. **Launch Dashboard**:
   ```bash
   python -m streamlit run app.py
   ```

---
*This project highlights the power of Few-Shot Learning in providing reliable medical AI solutions when data is a luxury.*
