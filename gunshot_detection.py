#!/usr/bin/env python3
"""
Gunshot Audio Detection using Deep Learning

This script implements a neural network classifier to distinguish between 
gunshot and non-gunshot audio files using MFCC features.
"""

# Import required libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Audio processing
import librosa
import librosa.display

# Machine Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("🚀 Gunshot Audio Detection Project")
print("=" * 50)
print("Libraries imported successfully!")
print(f"TensorFlow version: {tf.__version__}")
print(f"Librosa version: {librosa.__version__}")

# Configuration parameters
SAMPLE_RATE = 22050  # Standard sample rate for audio processing
DURATION = 2.0  # Duration in seconds to load (adjust based on your data)
HOP_LENGTH = 512
N_MFCC = 13  # Number of MFCC coefficients

# Dataset paths
DATASET_PATH = "./dataset"
GUNSHOT_PATH = os.path.join(DATASET_PATH, "gunshot")
NO_GUNSHOT_PATH = os.path.join(DATASET_PATH, "non_gunshot")

print(f"\n📁 Dataset Configuration:")
print(f"Dataset path: {DATASET_PATH}")
print(f"Gunshot folder: {GUNSHOT_PATH}")
print(f"No-gunshot folder: {NO_GUNSHOT_PATH}")

def create_sample_dataset():
    """Create a sample dataset structure for demonstration."""
    os.makedirs(GUNSHOT_PATH, exist_ok=True)
    os.makedirs(NO_GUNSHOT_PATH, exist_ok=True)
    
    print(f"\n📂 Dataset structure created!")
    print(f"Please add your audio files to:")
    print(f"  - Gunshot audio files: {GUNSHOT_PATH}")
    print(f"  - Non-gunshot audio files: {NO_GUNSHOT_PATH}")
    print(f"Supported formats: .wav, .mp3, .flac, .m4a")

def load_audio_file(file_path, duration=DURATION, sr=SAMPLE_RATE):
    """Load an audio file and return the audio data."""
    try:
        audio, sr = librosa.load(file_path, sr=sr, duration=duration)
        return audio, sr
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

def extract_mfcc_features(audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC):
    """Extract MFCC features from audio data."""
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, hop_length=HOP_LENGTH)
    mfccs = mfccs.T  # Transpose to have time steps as rows
    return mfccs

def extract_features_from_file(file_path):
    """Extract MFCC features from an audio file."""
    audio, sr = load_audio_file(file_path)
    if audio is not None:
        mfccs = extract_mfcc_features(audio, sr)
        return mfccs
    return None

def pad_or_truncate_features(features, max_length=100):
    """Pad or truncate features to a fixed length."""
    if features.shape[0] > max_length:
        return features[:max_length]
    else:
        padding = np.zeros((max_length - features.shape[0], features.shape[1]))
        return np.vstack([features, padding])

def load_dataset():
    """Load the entire dataset and extract features."""
    features = []
    labels = []
    file_paths = []
    
    # Check if dataset folders exist
    if os.path.exists(GUNSHOT_PATH):
        gunshot_files = [f for f in os.listdir(GUNSHOT_PATH) if f.endswith(('.wav', '.mp3', '.flac', '.m4a'))]
        print(f"\n🎯 Found {len(gunshot_files)} gunshot audio files")
        
        print("Loading gunshot files...")
        for file in gunshot_files:
            file_path = os.path.join(GUNSHOT_PATH, file)
            mfcc_features = extract_features_from_file(file_path)
            if mfcc_features is not None:
                features.append(mfcc_features)
                labels.append(1)  # 1 for gunshot
                file_paths.append(file_path)
    else:
        print(f"⚠️  Warning: Gunshot folder not found at {GUNSHOT_PATH}")
        gunshot_files = []

    if os.path.exists(NO_GUNSHOT_PATH):
        no_gunshot_files = [f for f in os.listdir(NO_GUNSHOT_PATH) if f.endswith(('.wav', '.mp3', '.flac', '.m4a'))]
        print(f"🎵 Found {len(no_gunshot_files)} non-gunshot audio files")
        
        print("Loading non-gunshot files...")
        for file in no_gunshot_files:
            file_path = os.path.join(NO_GUNSHOT_PATH, file)
            mfcc_features = extract_features_from_file(file_path)
            if mfcc_features is not None:
                features.append(mfcc_features)
                labels.append(0)  # 0 for non-gunshot
                file_paths.append(file_path)
    else:
        print(f"⚠️  Warning: No-gunshot folder not found at {NO_GUNSHOT_PATH}")
        no_gunshot_files = []
    
    print(f"\n📊 Dataset Summary:")
    print(f"Total files processed: {len(features)}")
    print(f"Gunshot samples: {sum(labels)}")
    print(f"Non-gunshot samples: {len(labels) - sum(labels)}")
    
    return features, labels, file_paths

def preprocess_data(features, labels, max_length=100):
    """Preprocess the data for training."""
    if len(features) == 0:
        print("❌ No features to preprocess!")
        return None, None
    
    # Pad or truncate all features to the same length
    processed_features = []
    for feature in features:
        processed_feature = pad_or_truncate_features(feature, max_length)
        processed_features.append(processed_feature)
    
    # Convert to numpy arrays
    X = np.array(processed_features)
    y = np.array(labels)
    
    print(f"\n🔧 Data Preprocessing:")
    print(f"Processed features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    return X, y

def create_model(input_shape):
    """Create a neural network model for gunshot detection."""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(32, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def create_simple_model(input_shape):
    """Create a simpler neural network model for cases with limited data."""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model(model, X_train, y_train, X_test, y_test, epochs=50, batch_size=32):
    """Train the neural network model."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
    ]
    
    print(f"\n🏋️  Training Model:")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_test)}")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def evaluate_model(model, X_test, y_test):
    """Evaluate the model and display metrics."""
    if model is None or X_test is None:
        print("❌ No model or test data available for evaluation.")
        return None, None
    
    # Make predictions
    y_pred_proba = model.predict(X_test)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n📈 Model Evaluation:")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    
    # Handle case where we might have only one class
    unique_classes = np.unique(y_test)
    if len(unique_classes) == 2:
        print(classification_report(y_test, y_pred, target_names=['No Gunshot', 'Gunshot']))
    else:
        print(classification_report(y_test, y_pred, labels=unique_classes))
    
    return y_pred, y_pred_proba

def predict_gunshot(audio_file_path, model=None, threshold=0.5):
    """Predict whether an audio file contains a gunshot or not."""
    if model is None:
        return {
            'error': 'No trained model available. Please train a model first.',
            'prediction': None,
            'probability': None,
            'is_gunshot': None
        }
    
    try:
        # Extract features from the audio file
        mfcc_features = extract_features_from_file(audio_file_path)
        
        if mfcc_features is None:
            return {
                'error': f'Failed to load audio file: {audio_file_path}',
                'prediction': None,
                'probability': None,
                'is_gunshot': None
            }
        
        # Preprocess features
        processed_features = pad_or_truncate_features(mfcc_features, max_length=100)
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

def save_model_and_preprocessing(model, model_path="gunshot_detection_model.h5"):
    """Save the trained model and preprocessing parameters."""
    if model is None:
        print("❌ No model to save.")
        return
    
    try:
        model.save(model_path)
        print(f"💾 Model saved successfully to: {model_path}")
        
        preprocessing_params = {
            'sample_rate': SAMPLE_RATE,
            'duration': DURATION,
            'hop_length': HOP_LENGTH,
            'n_mfcc': N_MFCC,
            'max_length': 100
        }
        
        import json
        with open('preprocessing_params.json', 'w') as f:
            json.dump(preprocessing_params, f)
        print("💾 Preprocessing parameters saved to: preprocessing_params.json")
        
    except Exception as e:
        print(f"❌ Error saving model: {e}")

def main():
    """Main function to run the complete pipeline."""
    print("\n" + "="*60)
    print("🎯 GUNSHOT AUDIO DETECTION - MAIN PIPELINE")
    print("="*60)
    
    # Step 1: Create dataset structure
    create_sample_dataset()
    
    # Step 2: Load dataset
    features, labels, file_paths = load_dataset()
    
    if len(features) == 0:
        print("\n❌ No audio files found!")
        print("Please add audio files to the dataset folders and run again.")
        return
    
    # Step 3: Preprocess data
    X, y = preprocess_data(features, labels)
    
    if X is None:
        print("❌ Failed to preprocess data!")
        return
    
    # Step 4: Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Data Split:")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    print(f"Training gunshot samples: {sum(y_train)}")
    print(f"Training non-gunshot samples: {len(y_train) - sum(y_train)}")
    print(f"Testing gunshot samples: {sum(y_test)}")
    print(f"Testing non-gunshot samples: {len(y_test) - sum(y_test)}")
    
    # Step 5: Create model
    input_shape = X_train.shape[1:]
    print(f"\n🧠 Model Creation:")
    print(f"Input shape: {input_shape}")
    
    if len(X_train) > 100:
        model = create_model(input_shape)
        print("Using LSTM model (suitable for larger datasets)")
    else:
        model = create_simple_model(input_shape)
        print("Using simple dense model (suitable for smaller datasets)")
    
    # Step 6: Train model
    epochs = min(100, max(20, len(X_train) // 10))
    batch_size = min(32, max(8, len(X_train) // 20))
    
    history = train_model(model, X_train, y_train, X_test, y_test, epochs, batch_size)
    
    # Step 7: Evaluate model
    y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
    
    # Step 8: Save model
    save_model_and_preprocessing(model)
    
    # Step 9: Test prediction function
    print(f"\n🔮 Testing Prediction Function:")
    if len(file_paths) > 0:
        test_file = file_paths[0]
        print(f"Testing with: {os.path.basename(test_file)}")
        result = predict_gunshot(test_file, model)
        
        if result['error'] is None:
            print(f"✅ Prediction: {result['prediction']}")
            print(f"📊 Probability: {result['probability']:.4f}")
            print(f"🎯 Confidence: {result['confidence']:.4f}")
        else:
            print(f"❌ Error: {result['error']}")
    
    print(f"\n🎉 Pipeline completed successfully!")
    print(f"📁 Model saved as: gunshot_detection_model.h5")
    print(f"📁 Parameters saved as: preprocessing_params.json")
    print(f"\n💡 To predict new audio files, use:")
    print(f"   result = predict_gunshot('path/to/audio.wav', model)")

if __name__ == "__main__":
    main()
