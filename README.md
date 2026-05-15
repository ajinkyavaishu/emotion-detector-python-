# Multimodal Emotion Detection System

This project detects human emotions using three different modalities:
1. Facial Expressions (Webcam via OpenCV and CNN/DeepFace)
2. Voice/Audio (Microphone via Librosa and Machine Learning)
3. Text Input (NLP via NLTK/Scikit-learn)

## Architecture

1. **Face Emotion Detection**: Real-time webcam processing using CNNs to detect emotions like Happy, Sad, Angry, etc.
2. **Text Emotion Detection**: Natural Language Processing (NLP) models classifying user text input into emotional states.
3. **Voice Emotion Detection**: Audio feature extraction (MFCC) and model prediction from user speech.
4. **Multimodal Fusion**: Combining all three inputs to generate a final consolidated emotion prediction.
5. **GUI**: Built with Streamlit for a fast, modern, and interactive user experience.

## Installation

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run app.py
```
