# CodeAlpha Internship - Machine Learning Projects

Consolidated repository containing 4 comprehensive machine learning projects from the CodeAlpha internship program.

## 📁 Project Structure

### [1. Credit Scoring Model](./01-Credit-Scoring-Model)
**Task 1** - Binary Classification for Creditworthiness
- Dataset: German Credit (OpenML)
- Models: Logistic Regression, Random Forest, XGBoost, Gradient Boosting
- Goal: Predict credit approval decisions

### [2. Disease Prediction from Medical Data](./02-Disease-Prediction-from-Medical-Data)
**Task 4** - Medical Data Classification
- Datasets: Heart Disease, Diabetes, Breast Cancer
- Models: Logistic Regression, Random Forest, SVM, XGBoost
- Goal: Classify disease presence using medical features

### [3. Emotion Recognition from Speech](./03-Emotion-Recognition-from-Speech)
**Task 2** - Audio Classification with Deep Learning
- Dataset: TESS (Toronto Emotional Speech Set)
- Models: Dense NN, CNN, LSTM
- Goal: Classify emotions from speech audio (7 classes)
- Features: MFCC (Mel-Frequency Cepstral Coefficients)

### [4. Handwritten Character Recognition](./04-Handwritten-Character-Recognition)
**Task 3** - Computer Vision with CNNs
- Dataset: EMNIST (Extended MNIST, 62 classes)
- Models: CNN, Advanced CNN with Batch Normalization
- Goal: Recognize handwritten digits and letters

## 🛠️ Installation & Setup

Each project has its own `requirements.txt`. To set up:

```bash
# Navigate to a project directory
cd 01-Credit-Scoring-Model

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

## 📊 Common Technologies

- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn, XGBoost
- **Deep Learning**: TensorFlow/Keras
- **Audio Processing**: Librosa
- **Notebooks**: Jupyter

## 🎓 Learning Outcomes

These projects cover:
- ✅ Data preprocessing and EDA
- ✅ Feature engineering
- ✅ Model selection and comparison
- ✅ Hyperparameter tuning
- ✅ Model evaluation and metrics
- ✅ Deep learning architectures
- ✅ Classification tasks

## 📝 Notes

- Each project includes comprehensive documentation and comments
- All notebooks follow best practices for ML workflows
- Datasets are either built-in (sklearn, TensorFlow) or publicly available
- Models are trained and evaluated with appropriate metrics

## 🚀 Getting Started

1. Clone or download this repository
2. Choose a project to work on
3. Follow the README in each project folder
4. Run the Jupyter notebook end-to-end
5. Experiment with hyperparameters and features

---

**Created as part of CodeAlpha Machine Learning Internship Program**
