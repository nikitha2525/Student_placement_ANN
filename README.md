# 🎓 Day 51 — ANN for Student Placement Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-API-D00000?style=flat-square&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Preprocessing-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=flat-square&logo=pandas&logoColor=white)
![Challenge](https://img.shields.io/badge/100%20Days%20AI%2FML-Day%2051-blueviolet?style=flat-square)

**A deeper neural network does not automatically mean a better model. Good data, proper preprocessing, and relevant features matter more than simply increasing the number of layers.**

</div>

---

## 📌 Overview

Campus placement prediction is a real-world binary classification problem — a student either gets placed or doesn't. While logistic regression or decision trees can model this linearly, an **Artificial Neural Network** can capture complex, nonlinear interactions between features like CGPA, communication skills, and project experience that simpler models miss.

Day 51 builds a complete **ANN-based Placement Prediction System** using TensorFlow, with ReLU hidden layers and a Sigmoid output — the standard architecture for binary classification.

> **Hard truth learned today:** A deeper neural network does not automatically mean a better model. Good data, proper preprocessing, and relevant features matter more than simply increasing the number of layers.

---

## 🏗️ System Architecture

```
  INPUT FEATURES (6)              HIDDEN LAYERS                  OUTPUT
  ┌─────────────────┐
  │ CGPA            │──┐
  │ Aptitude Score  │  │    ┌──────────┐    ┌──────────┐    ┌──────────┐
  │ Communication   │  ├───►│ Dense(64)│───►│ Dense(32)│───►│ Dense(1) │───► 0 or 1
  │ Internship Exp  │  │    │  ReLU    │    │  ReLU    │    │ Sigmoid  │    Placed /
  │ Project Exp     │  │    └──────────┘    └──────────┘    └──────────┘  Not Placed
  │ Technical Skills│──┘
  └─────────────────┘
         │
   StandardScaler
   (normalize inputs)
```

---

## 🧠 ANN Architecture — Layer by Layer

### What each layer learns

```
Layer              Units    Activation    Role
─────────────────────────────────────────────────────────────────
Input              6        —             Receives normalized features
Hidden Layer 1     64       ReLU          Learns low-level feature combos
                                          e.g., CGPA × Aptitude interactions
Hidden Layer 2     32       ReLU          Learns higher-level patterns
                                          e.g., profile strength indicator
Output Layer       1        Sigmoid       Outputs P(placed) ∈ (0, 1)
                                          > 0.5 → Placed ✅
                                          ≤ 0.5 → Not Placed ❌
```

### Forward Propagation

At each neuron:

$$z^{[l]} = W^{[l]} \cdot a^{[l-1]} + b^{[l]}$$

$$a^{[l]} = f\left(z^{[l]}\right)$$

Where:
- $W^{[l]}$ = weight matrix for layer $l$
- $b^{[l]}$ = bias vector for layer $l$
- $f$ = activation function (ReLU for hidden, Sigmoid for output)
- $a^{[l]}$ = activated output passed to next layer

---

## ⚡ Activation Functions

### ReLU — Hidden Layers

$$f(x) = \max(0, x)$$

```
Output
  │            /
  │           /
  │          /
  │         /
  │────────/──────── Input
           0
```

| Why ReLU in hidden layers? |
|---|
| ✅ No vanishing gradient for positive values |
| ✅ Sparse activation — not all neurons fire |
| ✅ Computationally cheap |
| ✅ Faster convergence than Sigmoid/Tanh |
| ⚠️ Dead neuron risk if inputs are always negative |

---

### Sigmoid — Output Layer

$$f(x) = \frac{1}{1 + e^{-x}}$$

```
Output
 1 │             ────────────
   │           ╱
0.5│──────────╱  ← Decision boundary
   │        ╱
 0 │───────╱
   └────────────────── Input
         -5   0   5
```

| Why Sigmoid in the output? |
|---|
| ✅ Output ∈ (0, 1) → interpretable as probability |
| ✅ P(placed) > 0.5 → classify as Placed |
| ✅ Compatible with Binary Cross-Entropy loss |
| ⚠️ Saturates at extremes — don't use in hidden layers |

---

## 📊 Dataset Features

| Feature | Type | Description | Example |
|---|---|---|---|
| `cgpa` | Numerical | Cumulative Grade Point Average | 8.4 |
| `aptitude_score` | Numerical | Aptitude test percentile (0–100) | 76 |
| `communication_skills` | Ordinal | Rating 1–10 | 7 |
| `internship_experience` | Binary | Has internship (1) or not (0) | 1 |
| `project_experience` | Ordinal | Number of projects completed | 3 |
| `technical_skills` | Ordinal | Technical skill rating 1–10 | 8 |
| **`placed`** | **Binary** | **Target: 1 = Placed, 0 = Not Placed** | **1** |

---

## 🔬 What I Implemented

```python
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ─── 1. Load Dataset ────────────────────────────────────────────────────────────
df = pd.read_csv('placement_data.csv')

X = df[['cgpa', 'aptitude_score', 'communication_skills',
         'internship_experience', 'project_experience', 'technical_skills']].values
y = df['placed'].values

# ─── 2. Preprocessing ───────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples : {X_train.shape[0]}")
print(f"Test samples     : {X_test.shape[0]}")
print(f"Placement rate   : {y.mean():.1%}")

# ─── 3. Build ANN ───────────────────────────────────────────────────────────────
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],),
                       name='hidden_layer_1'),
    keras.layers.Dropout(0.3),                         # Prevent overfitting
    keras.layers.Dense(32, activation='relu',
                       name='hidden_layer_2'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(1, activation='sigmoid',
                       name='output_layer')             # Binary classification
])

# ─── 4. Compile ─────────────────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',                         # Standard for binary clf
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

model.summary()

# ─── 5. Train ───────────────────────────────────────────────────────────────────
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=1
)

# ─── 6. Evaluate ────────────────────────────────────────────────────────────────
test_loss, test_acc, test_auc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy : {test_acc:.4f}")
print(f"Test AUC      : {test_auc:.4f}")

y_pred_prob = model.predict(X_test).flatten()
y_pred = (y_pred_prob >= 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Not Placed', 'Placed']))

# ─── 7. Plot Training Curves ────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history.history['loss'],     label='Train Loss')
ax1.plot(history.history['val_loss'], label='Val Loss')
ax1.set_title('Loss Curve')
ax1.set_xlabel('Epoch')
ax1.legend()

ax2.plot(history.history['accuracy'],     label='Train Accuracy')
ax2.plot(history.history['val_accuracy'], label='Val Accuracy')
ax2.set_title('Accuracy Curve')
ax2.set_xlabel('Epoch')
ax2.legend()

plt.tight_layout()
plt.savefig('outputs/training_curves.png', dpi=150)
plt.show()

# ─── 8. Predict for New Student ─────────────────────────────────────────────────
def predict_placement(cgpa, aptitude, communication,
                       internship, projects, technical):
    features = np.array([[cgpa, aptitude, communication,
                           internship, projects, technical]])
    features_scaled = scaler.transform(features)
    prob = model.predict(features_scaled, verbose=0)[0][0]
    result = "✅ PLACED" if prob >= 0.5 else "❌ NOT PLACED"
    print(f"Placement Probability : {prob:.1%}")
    print(f"Prediction            : {result}")

# Test with a sample student profile
predict_placement(
    cgpa=8.5,
    aptitude=80,
    communication=8,
    internship=1,
    projects=3,
    technical=9
)
```

---

## 🔄 Training Pipeline

```
Raw Placement Dataset
        │
        ▼
┌───────────────────┐
│   Preprocessing   │  StandardScaler → zero mean, unit variance
│                   │  stratify=y → preserve class balance in split
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│    ANN Model      │  Dense(64,ReLU) → Dropout(0.3)
│   (TensorFlow)    │  Dense(32,ReLU) → Dropout(0.2)
│                   │  Dense(1,Sigmoid)
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│     Compile       │  Loss: Binary Cross-Entropy
│                   │  Optimizer: Adam(lr=0.001)
│                   │  Metrics: Accuracy + AUC
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│      Train        │  100 epochs, batch_size=16
│                   │  EarlyStopping (patience=10)
│                   │  restore_best_weights=True
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│     Evaluate      │  Accuracy, AUC, Classification Report
│                   │  Confusion Matrix
└────────┬──────────┘
         │
         ▼
  Placement Probability
  for new student profile
```

---

## 💡 Key Learnings

- **ANN captures complex patterns** that logistic regression misses — e.g., a student with low CGPA but high communication and internship experience may still get placed
- **ReLU improves hidden layer learning** — faster convergence, no vanishing gradient on positive activations
- **Sigmoid is ideal for binary output** — directly interpretable as placement probability
- **Data quality and feature selection are critical** — noisy or irrelevant features confuse the network more than a shallow model would tolerate
- **Dropout prevents overfitting** — especially important when training data is limited (common in campus datasets)
- **EarlyStopping saves training time** and picks the best generalization checkpoint automatically

---

## 🆚 ANN vs Traditional Models for Placement Prediction

| Model | Captures Nonlinearity | Feature Interactions | Interpretability | Performance |
|---|---|---|---|---|
| Logistic Regression | ❌ | Limited | ✅ High | Baseline |
| Decision Tree | ✅ | ✅ | ✅ Medium | Moderate |
| Random Forest | ✅ | ✅ | ⚠️ Low | Good |
| **ANN (this project)** | **✅** | **✅ Deep** | **⚠️ Low** | **Best** |

---

## ⚠️ Limitations

| Challenge | Detail |
|---|---|
| Small dataset | ANNs need sufficient data — few hundred samples may underfit |
| Class imbalance | If placements are rare, use `class_weight` or SMOTE |
| Black-box predictions | ANN decisions are hard to explain to students or institutions |
| Feature leakage | Including post-placement info as features inflates accuracy |
| Threshold tuning | Default 0.5 may not be optimal — tune based on precision/recall needs |

---

## 🗂️ Project Structure

```
day-51-ann-placement/
├── placement_ann.py             # Main training + evaluation script
├── predict.py                   # Student profile prediction interface
├── data/
│   └── placement_data.csv
├── models/
│   └── placement_model.h5
├── outputs/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/your-username/day-51-ann-placement
cd day-51-ann-placement
pip install -r requirements.txt
python placement_ann.py
```

**Requirements:**
```
tensorflow>=2.10
pandas
numpy
scikit-learn
matplotlib
```

---

## 🔗 Part of the 100 Days AI/ML Engineer Challenge

> Day 51 of 100 — Deep Learning Applied: ANN for Real-World Binary Classification

| ← Previous | Current | Next → |
|---|---|---|
| [Day 49 — LSTM Next Word](#) | **Day 51 — ANN Placement** | [Day 52](#) |



---

<div align="center">
<sub>Built with curiosity · Part of #100DaysOfAIML · #ANN #DeepLearning #TensorFlow #PlacementPrediction #BinaryClassification #ReLU #Sigmoid</sub>
</div>
