# Emotion Recognition from Speech

This is **Task 2: Emotion Recognition from Speech** from the CodeAlpha ML internship.

## Task Objective
Classify human emotions from speech audio using deep learning.

## Project Structure
- `CodeAlpha_EmotionRecognition.ipynb` - Complete workflow with audio feature extraction and model training
- `requirements.txt` - Python dependencies
- `README.md` - Documentation

## Dataset
- TESS (Toronto Emotional Speech Set) - 5600 audio files with 7 emotions
- Download from: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess

## Emotions Classified
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise (ps)

## Features Used
- MFCC (Mel-Frequency Cepstral Coefficients)

## Models Used
- Dense Neural Network
- Convolutional Neural Network (CNN)
- LSTM (Long Short-Term Memory)

## How To Run
1. Install dependencies: `pip install -r requirements.txt`
2. Download TESS dataset from Kaggle
3. Launch Jupyter: `jupyter notebook`
4. Open and run `CodeAlpha_EmotionRecognition.ipynb`

## Evaluation Metrics
- Accuracy
- Precision, Recall, F1-Score
- Confusion Matrix
- Classification Report
