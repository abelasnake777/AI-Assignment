import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

def create_nn_model(input_shape, num_classes=3):
    """
    Creates a neural network for multi-class classification
    
    Args:
        input_shape: Shape of input features
        num_classes: Number of output classes (3 for this problem)
    
    Returns:
        A Keras model
    """
    
    # Model architecture
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # First hidden layer with batch normalization and dropout
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Second hidden layer
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Third hidden layer
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Fourth hidden layer
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def create_alternative_simpler_model(input_shape, num_classes=3):
    """Alternative simpler architecture for comparison"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def create_deeper_model(input_shape, num_classes=3):
    """Alternative deeper architecture for comparison"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.1),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# Example usage
if __name__ == "__main__":
    # Based on your dataset structure
    # Count features (excluding target columns)
    num_features = 369  # Count of columns before Target_Minor
    
    # Create the main model
    model = create_nn_model(input_shape=(num_features,))
    
    # Display model architecture
    print("="*60)
    print("NEURAL NETWORK ARCHITECTURE")
    print("="*60)
    model.summary()
    
    # Create alternative models
    simple_model = create_alternative_simpler_model(input_shape=(num_features,))
    deep_model = create_deeper_model(input_shape=(num_features,))
    
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    print(f"Main Model: {model.count_params():,} parameters")
    print(f"Simple Model: {simple_model.count_params():,} parameters")
    print(f"Deep Model: {deep_model.count_params():,} parameters")
    
    # Visual representation of the main architecture
    print("\n" + "="*60)
    print("ARCHITECTURE DIAGRAM (Text Representation)")
    print("="*60)
    print("""
    INPUT LAYER: 369 neurons (matching feature count)
        │
    ┌───▼────────┐
    │ DENSE 256  │
    │ ReLU       │
    │ BatchNorm  │
    │ Dropout 0.3│
    └───┬────────┘
        │
    ┌───▼────────┐
    │ DENSE 128  │
    │ ReLU       │
    │ BatchNorm  │
    │ Dropout 0.3│
    └───┬────────┘
        │
    ┌───▼────────┐
    │ DENSE 64   │
    │ ReLU       │
    │ BatchNorm  │
    │ Dropout 0.2│
    └───┬────────┘
        │
    ┌───▼────────┐
    │ DENSE 32   │
    │ ReLU       │
    │ BatchNorm  │
    │ Dropout 0.2│
    └───┬────────┘
        │
    ┌───▼────────────┐
    │ OUTPUT: DENSE 3│
    │ Softmax        │
    └────────────────┘
    """)
