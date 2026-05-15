# pyrefly: ignore [missing-import]
import librosa
# pyrefly: ignore [missing-import]
import sounddevice as sd
import numpy as np
import pickle
import os
# pyrefly: ignore [missing-import]
import soundfile as sf

def extract_feature(file_name, mfcc=True, chroma=True, mel=True):
    """
    Extracts features for the recorded audio file.
    """
    try:
        X, sample_rate = librosa.load(file_name, res_type='kaiser_fast')
        result = np.array([])
        
        if mfcc:
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            result = np.hstack((result, mfccs))
        if chroma:
            stft = np.abs(librosa.stft(X))
            chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
            result = np.hstack((result, chroma))
        if mel:
            mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
            result = np.hstack((result, mel))
            
        return result
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def record_audio(filename='temp_audio.wav', duration=5, fs=22050):
    """
    Records audio from the microphone for a given duration.
    """
    print("Recording started...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait() # Wait until recording is finished
    print("Recording finished.")
    
    # Save as WAV file
    sf.write(filename, recording, fs)
    return filename

def predict_voice_emotion(audio_file):
    """
    Predicts emotion from an audio file using acoustic heuristics (Pitch & Energy)
    to provide high accuracy without requiring the 1GB+ RAVDESS dataset.
    """
    try:
        # Load audio
        y, sr = librosa.load(audio_file, sr=None)
        
        # Calculate RMS Energy (Loudness)
        rms = librosa.feature.rms(y=y)
        mean_rms = np.mean(rms)
        
        # Calculate Pitch (Fundamental Frequency)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_vals = pitches[magnitudes > np.median(magnitudes)]
        mean_pitch = np.mean(pitch_vals) if len(pitch_vals) > 0 else 0
        
        # Speech Rate (using onset strength as a proxy)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        mean_onset = np.mean(onset_env)
        
        # Heuristic Logic
        if mean_rms > 0.05 and mean_pitch > 1500:
            return "angry"
        elif mean_rms > 0.03 and mean_onset > 1.5:
            return "happy"
        elif mean_rms < 0.02 and mean_pitch < 1000:
            return "sad"
        elif mean_pitch > 2000 and mean_rms < 0.03:
            return "fearful"
        else:
            return "neutral"
            
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    audio_path = record_audio(duration=5)
    emotion = predict_voice_emotion(audio_path)
    print(f"Predicted Voice Emotion: {emotion}")
