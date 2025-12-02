#!/usr/bin/env python3
"""
Test Script for Gunshot Audio Detection Model

This script demonstrates how to test the trained model on specific audio files.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import librosa
import json

# Load the trained model and preprocessing parameters
def load_model_and_params():
    """Load the saved model and preprocessing parameters."""
    try:
        # Load the model
        model = keras.models.load_model('gunshot_detection_model.h5')
        print("✅ Model loaded successfully!")
        
        # Load preprocessing parameters
        with open('preprocessing_params.json', 'r') as f:
            params = json.load(f)
        print("✅ Preprocessing parameters loaded successfully!")
        
        return model, params
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

def extract_mfcc_features(audio, sr=22050, n_mfcc=13, hop_length=512):
    """Extract MFCC features from audio data."""
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    mfccs = mfccs.T  # Transpose to have time steps as rows
    return mfccs

def pad_or_truncate_features(features, max_length=100):
    """Pad or truncate features to a fixed length."""
    if features.shape[0] > max_length:
        return features[:max_length]
    else:
        padding = np.zeros((max_length - features.shape[0], features.shape[1]))
        return np.vstack([features, padding])

def predict_gunshot(audio_file_path, model, params, threshold=0.5):
    """Predict whether an audio file contains a gunshot or not."""
    try:
        # Load audio file
        audio, sr = librosa.load(audio_file_path, sr=params['sample_rate'], duration=params['duration'])
        
        # Extract MFCC features
        mfcc_features = extract_mfcc_features(audio, sr, params['n_mfcc'], params['hop_length'])
        
        # Preprocess features
        processed_features = pad_or_truncate_features(mfcc_features, params['max_length'])
        input_features = processed_features.reshape(1, *processed_features.shape)
        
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

def test_single_file(audio_file_path, model, params):
    """Test a single audio file and display results."""
    print(f"\n🔍 Testing: {os.path.basename(audio_file_path)}")
    print(f"📁 Path: {audio_file_path}")
    
    result = predict_gunshot(audio_file_path, model, params)
    
    if result['error'] is None:
        print(f"✅ Prediction: {result['prediction']}")
        print(f"📊 Probability: {result['probability']:.4f}")
        print(f"🎯 Confidence: {result['confidence']:.4f}")
        
        # Add interpretation
        if result['probability'] > 0.8:
            print("🔥 High confidence prediction")
        elif result['probability'] > 0.6:
            print("⚡ Moderate confidence prediction")
        else:
            print("🤔 Low confidence prediction")
    else:
        print(f"❌ Error: {result['error']}")

def test_multiple_files(file_paths, model, params):
    """Test multiple audio files."""
    print(f"\n🎯 Testing {len(file_paths)} audio files:")
    print("=" * 60)
    
    results = []
    for i, file_path in enumerate(file_paths, 1):
        print(f"\n[{i}/{len(file_paths)}]")
        result = predict_gunshot(file_path, model, params)
        results.append(result)
        
        if result['error'] is None:
            print(f"📁 File: {os.path.basename(file_path)}")
            print(f"🎯 Prediction: {result['prediction']}")
            print(f"📊 Probability: {result['probability']:.4f}")
            print(f"🎪 Confidence: {result['confidence']:.4f}")
        else:
            print(f"❌ Error: {result['error']}")
    
    # Summary
    print(f"\n📈 Summary:")
    successful_predictions = [r for r in results if r['error'] is None]
    gunshot_predictions = [r for r in successful_predictions if r['is_gunshot']]
    non_gunshot_predictions = [r for r in successful_predictions if not r['is_gunshot']]
    
    print(f"✅ Successful predictions: {len(successful_predictions)}/{len(file_paths)}")
    print(f"🔫 Predicted as Gunshot: {len(gunshot_predictions)}")
    print(f"🔇 Predicted as No Gunshot: {len(non_gunshot_predictions)}")
    
    if gunshot_predictions:
        avg_gunshot_prob = np.mean([r['probability'] for r in gunshot_predictions])
        print(f"📊 Average gunshot probability: {avg_gunshot_prob:.4f}")
    
    if non_gunshot_predictions:
        avg_non_gunshot_prob = np.mean([r['probability'] for r in non_gunshot_predictions])
        print(f"📊 Average non-gunshot probability: {avg_non_gunshot_prob:.4f}")

def main():
    """Main function to demonstrate testing."""
    print("🚀 Gunshot Audio Detection - Test Script")
    print("=" * 50)
    
    # Load model and parameters
    model, params = load_model_and_params()
    if model is None:
        print("❌ Cannot proceed without a trained model!")
        return
    
    print(f"\n📋 Model Configuration:")
    print(f"Sample Rate: {params['sample_rate']} Hz")
    print(f"Duration: {params['duration']} seconds")
    print(f"MFCC Coefficients: {params['n_mfcc']}")
    print(f"Max Length: {params['max_length']} time steps")
    
    # Example 1: Test a single file
    print(f"\n" + "="*60)
    print("🎯 EXAMPLE 1: Testing a single audio file")
    print("="*60)
    
    # Test with a gunshot file from your dataset
    gunshot_file = "dataset/gunshot/1 (1).wav"
    if os.path.exists(gunshot_file):
        test_single_file(gunshot_file, model, params)
    else:
        print(f"❌ Gunshot test file not found: {gunshot_file}")
    
    # Test with a non-gunshot file from your dataset
    non_gunshot_file = "dataset/non_gunshot/3-146033-A-13.wav"
    if os.path.exists(non_gunshot_file):
        test_single_file(non_gunshot_file, model, params)
    else:
        print(f"❌ Non-gunshot test file not found: {non_gunshot_file}")
    
    # Example 2: Test multiple files
    print(f"\n" + "="*60)
    print("🎯 EXAMPLE 2: Testing multiple audio files")
    print("="*60)
    
    # Get some sample files from both categories
    test_files = []
    
    # Add gunshot files
    gunshot_dir = "dataset/gunshot"
    if os.path.exists(gunshot_dir):
        gunshot_files = [os.path.join(gunshot_dir, f) for f in os.listdir(gunshot_dir)[:3]]
        test_files.extend(gunshot_files)
    
    # Add non-gunshot files
    non_gunshot_dir = "dataset/non_gunshot"
    if os.path.exists(non_gunshot_dir):
        non_gunshot_files = [os.path.join(non_gunshot_dir, f) for f in os.listdir(non_gunshot_dir)[:3]]
        test_files.extend(non_gunshot_files)
    
    if test_files:
        test_multiple_files(test_files, model, params)
    else:
        print("❌ No test files found in dataset directories")
    
    # Example 3: Interactive testing
    print(f"\n" + "="*60)
    print("🎯 EXAMPLE 3: Interactive Testing")
    print("="*60)
    print("💡 To test your own audio files, use this code:")
    print("""
# Load model and parameters
model, params = load_model_and_params()

# Test your audio file
result = predict_gunshot('path/to/your/audio.wav', model, params)

if result['error'] is None:
    print(f"Prediction: {result['prediction']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Confidence: {result['confidence']:.4f}")
else:
    print(f"Error: {result['error']}")
    """)
    
    print(f"\n🎉 Testing completed successfully!")

if __name__ == "__main__":
    main()
