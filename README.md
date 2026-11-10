# CodeAlpha Internship — Machine Learning Projects

This repository brings together **four machine-learning projects** completed as part of the CodeAlpha internship. Each task has its own project folder with its notebook, dependencies, and documentation.

## Tasks

### Task 1 — Credit Scoring Model
[Open project folder](./01-Credit-Scoring-Model)

Predict creditworthiness from financial data using classification models.

- **Dataset:** German Credit (OpenML)
- **Models:** Logistic Regression, Random Forest, XGBoost, and Gradient Boosting
- **Goal:** Predict credit approval decisions

### Task 2 — Emotion Recognition from Speech
[Open project folder](./03-Emotion-Recognition-from-Speech)

Classify emotions in speech audio using audio features and deep-learning models.

- **Dataset:** TESS (Toronto Emotional Speech Set)
- **Models:** Dense neural network, CNN, and LSTM
- **Features:** MFCC (Mel-Frequency Cepstral Coefficients)
- **Goal:** Classify speech into seven emotion classes

### Task 3 — Handwritten Character Recognition
[Open project folder](./04-Handwritten-Character-Recognition)

Recognize handwritten digits and letters using convolutional neural networks.

- **Dataset:** EMNIST (Extended MNIST, 62 classes)
- **Models:** CNN and an advanced CNN with batch normalization
- **Goal:** Recognize handwritten characters

### Task 4 — Disease Prediction from Medical Data
[Open project folder](./02-Disease-Prediction-from-Medical-Data)

Build classification models to predict disease presence from structured medical data.

- **Datasets:** Heart Disease, Diabetes, and Breast Cancer
- **Models:** Logistic Regression, Random Forest, SVM, and XGBoost
- **Goal:** Classify disease presence using medical features

## Repository structure

```text
CodeAlpha-Internship/
├── 01-Credit-Scoring-Model/                 # Task 1
├── 02-Disease-Prediction-from-Medical-Data/ # Task 4
├── 03-Emotion-Recognition-from-Speech/      # Task 2
├── 04-Handwritten-Character-Recognition/    # Task 3
└── README.md
```

The folder prefixes identify the projects; the task numbers above reflect the CodeAlpha task assignments.

## Getting started

Each project has its own `requirements.txt` and README. For example, to run Task 1:

```bash
cd 01-Credit-Scoring-Model
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Then open the notebook described in that project's README. Repeat from the corresponding folder for another task.

## Technologies and learning outcomes

The projects use Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, TensorFlow/Keras, Librosa, and Jupyter. Together they cover data cleaning, exploratory analysis, feature engineering, model selection, evaluation, and classification with both traditional machine learning and deep learning.

---

Created as part of the CodeAlpha Machine Learning Internship Program.
