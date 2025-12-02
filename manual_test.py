import tensorflow as tf
import json
import librosa
import numpy as np

# Load model and parameters
model = tf.keras.models.load_model('gunshot_detection_model.h5', compile=False)
with open('preprocessing_params.json', 'r') as f:
    params = json.load(f)

# Test your audio file
def test_audio(file_path):
    audio, sr = librosa.load(file_path, sr=22050, duration=2.0)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfccs = mfccs.T
    
    # Pad/truncate to 100 time steps
    if mfccs.shape[0] > 100:
        mfccs = mfccs[:100]
    else:
        padding = np.zeros((100 - mfccs.shape[0], mfccs.shape[1]))
        mfccs = np.vstack([mfccs, padding])
    
    # Predict
    input_features = mfccs.reshape(1, *mfccs.shape)
    probability = model.predict(input_features, verbose=0)[0][0]
    
    prediction = "Gunshot" if probability > 0.5 else "No Gunshot"
    confidence = abs(probability - 0.5) * 2
    
    print(f"File: {file_path}")
    print(f"Prediction: {prediction}")
    print(f"Probability: {probability:.4f}")
    print(f"Confidence: {confidence:.4f}")
# Test your files
test_audio(r"C:\Gunshot audio detection\dataset\non_gunshot\1-5996-A-6.wav")