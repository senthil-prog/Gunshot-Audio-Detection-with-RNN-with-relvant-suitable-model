#!/usr/bin/env python3
"""
Interactive Gunshot Detection Tester

A simple script to test your own audio files with the trained model.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import librosa
import json

def load_model_and_params():
    """Load the saved model and preprocessing parameters."""
    try:
        model = keras.models.load_model('gunshot_detection_model.h5')
        with open('preprocessing_params.json', 'r') as f:
            params = json.load(f)
        return model, params
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

def predict_gunshot(audio_file_path, model, params, threshold=0.5):
    """Predict whether an audio file contains a gunshot or not."""
    try:
        # Load audio file
        audio, sr = librosa.load(audio_file_path, sr=params['sample_rate'], duration=params['duration'])
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=params['n_mfcc'], hop_length=params['hop_length'])
        mfccs = mfccs.T
        
        # Pad or truncate features
        if mfccs.shape[0] > params['max_length']:
            mfccs = mfccs[:params['max_length']]
        else:
            padding = np.zeros((params['max_length'] - mfccs.shape[0], mfccs.shape[1]))
            mfccs = np.vstack([mfccs, padding])
        
        # Reshape for model input
        input_features = mfccs.reshape(1, *mfccs.shape)
        
        # Make prediction
        probability = model.predict(input_features, verbose=0)[0][0]
        is_gunshot = probability > threshold
        
        return {
            'error': None,
            'prediction': 'Gunshot' if is_gunshot else 'No Gunshot',
            'probability': float(probability),
            'is_gunshot': bool(is_gunshot),
            'confidence': float(abs(probability - 0.5) * 2)
        }
        
    except Exception as e:
        return {
            'error': f'Error during prediction: {str(e)}',
            'prediction': None,
            'probability': None,
            'is_gunshot': None
        }

def main():
    """Interactive main function."""
    print("🎯 Interactive Gunshot Audio Detection")
    print("=" * 40)
    
    # Load model
    model, params = load_model_and_params()
    if model is None:
        print("❌ Cannot load model. Make sure 'gunshot_detection_model.h5' exists!")
        return
    
    print("✅ Model loaded successfully!")
    print(f"📊 Model trained on {params['sample_rate']} Hz audio, {params['duration']}s duration")
    
    while True:
        print(f"\n" + "-" * 50)
        print("🎵 Enter the path to an audio file to test:")
        print("   (or type 'quit' to exit)")
        
        audio_path = input("Input a path to a file:").strip()
        
        if audio_path.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not audio_path:
            print("❌ Please enter a valid file path!")
            continue
        
        if not os.path.exists(audio_path):
            print(f"❌ File not found: {audio_path}")
            continue
        
        # Test the file
        print(f"\n🔍 Analyzing: {os.path.basename(audio_path)}")
        result = predict_gunshot(audio_path, model, params)
        
        if result['error'] is None:
            print(f"✅ Prediction: {result['prediction']}")
            print(f"📊 Probability: {result['probability']:.4f}")
            print(f"🎯 Confidence: {result['confidence']:.4f}")
            
            # Interpretation
            if result['probability'] > 0.8:
                print("🔥 High confidence prediction")
            elif result['probability'] > 0.6:
                print("⚡ Moderate confidence prediction")
            elif result['probability'] > 0.4:
                print("🤔 Low confidence prediction")
            else:
                print("❌ Very low confidence prediction")
        else:
            print(f"❌ Error: {result['error']}")

if __name__ == "__main__":
    main()
