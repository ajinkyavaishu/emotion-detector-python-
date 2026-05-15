import os
import nltk
import re
from nltk.sentiment import SentimentIntensityAnalyzer

# Download lexicon on first run silently
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

def predict_text_emotion(text):
    """
    Predicts the emotion of a given text using NLTK VADER and custom heuristics.
    """
    try:
        clean_text = text.strip().lower()
        
        # --- Custom Heuristics based on user typing behavior ---
        # 1. Check for repeated letters at the end of words (e.g., 'hiiii', 'howww')
        # Regex looks for any character repeated 3 or more times consecutively
        if re.search(r'([a-z])\1{2,}', clean_text):
            # If the text has repeated letters, they are likely expressive/happy/excited
            return "happy"
            
        # 2. Check for very short, blunt texts (e.g., 'hi', 'ok', 'fine')
        if len(clean_text) <= 4 and clean_text in ['hi', 'hello', 'ok', 'fine', 'k', 'hmm']:
            # Short, blunt texts often imply sadness, being upset, or neutral
            return "sad"
            
        # --- Standard VADER Sentiment Analysis ---
        sia = SentimentIntensityAnalyzer()
        scores = sia.polarity_scores(text)
        
        compound = scores['compound']
        
        # Heuristic mapping from sentiment to emotion
        if compound >= 0.5:
            return "happy"
        elif compound <= -0.5:
            if any(word in clean_text for word in ['sad', 'depressed', 'cry', 'tear', 'heartbreak']):
                return "sad"
            return "angry"
        elif 0.1 <= compound < 0.5:
            return "happy" # mild happiness
        elif -0.5 < compound <= -0.1:
            return "sad" # mild sadness
        else:
            return "neutral"
            
    except Exception as e:
        return f"Error predicting emotion: {str(e)}"

if __name__ == "__main__":
    test_text = "I am so happy today!"
    print(f"Text: '{test_text}'")
    print(f"Predicted Emotion: {predict_text_emotion(test_text)}")
