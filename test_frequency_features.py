#!/usr/bin/env python3
"""
Script de prueba para verificar que las características de frecuencia central
se están incluyendo correctamente en el vector de características.
"""

import sys
import os
import numpy as np
import logging

# Add src to path
sys.path.append('src')

from data_loader import DataLoader

def test_frequency_features():
    """Test that frequency features are being included correctly"""
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing frequency features inclusion...")
    
    # Create a mock signal for testing
    sample_signal = np.random.randn(1000)  # 1000 samples
    
    # Test different signal classes
    test_classes = [
        'AM-DSB',      # 2.45 GHz
        'BPSK',        # 2.45 GHz
        'FMCW',        # 2.45 GHz
        'LTE',         # 5.9 GHz
        '5G_NR',       # 5.9 GHz
        'WiFi',        # 3.7 GHz (average)
        'ITS-G5'       # 5.9 GHz
    ]
    
    # Create data loader instance
    data_loader = DataLoader(
        train_dataset_path='dummy_path',  # Not used for this test
        samples_per_class=10
    )
    
    print("\nTesting frequency features for different signal classes:")
    print("=" * 60)
    
    for signal_class in test_classes:
        # Process signal with class information
        features = data_loader._process_signal(sample_signal, signal_class=signal_class)
        
        # Get expected frequency
        expected_freq = data_loader.frequency_mapping.get(signal_class, 0.0)
        
        print(f"\nSignal Class: {signal_class}")
        print(f"Expected Central Frequency: {expected_freq} GHz")
        print(f"Feature Vector Length: {len(features)}")
        
        # Extract frequency features (last 5 features)
        freq_features = features[-5:]
        print(f"Frequency Features: {freq_features}")
        
        # Verify frequency features
        normalized_freq = expected_freq / 6.0
        expected_features = np.array([
            normalized_freq,
            expected_freq,
            np.sin(2 * np.pi * normalized_freq),
            np.cos(2 * np.pi * normalized_freq),
            1.0 if expected_freq > 3.0 else 0.0
        ])
        
        # Check if features match expected values
        if np.allclose(freq_features, expected_features, atol=1e-6):
            print("✓ Frequency features match expected values")
        else:
            print("✗ Frequency features do not match expected values")
            print(f"Expected: {expected_features}")
    
    print("\n" + "=" * 60)
    print("Frequency features test completed!")
    
    # Test without signal class (should return default features)
    print("\nTesting without signal class (default features):")
    features_no_class = data_loader._process_signal(sample_signal, signal_class=None)
    freq_features_no_class = features_no_class[-5:]
    print(f"Default frequency features: {freq_features_no_class}")
    
    if np.allclose(freq_features_no_class, np.array([0.0, 0.0, 0.0, 0.0, 0.0])):
        print("✓ Default frequency features are correct")
    else:
        print("✗ Default frequency features are incorrect")

if __name__ == "__main__":
    test_frequency_features() 