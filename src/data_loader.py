import h5py
import numpy as np
import logging
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import scipy.signal
import pywt
from collections import Counter

class DataLoader:
    def __init__(self, train_dataset_path, test_dataset_path=None, data_percentage=1.0, 
                 stratified=True, samples_per_class=25, combine_am=True, random_state=42):
        """
        Initialize DataLoader with separate train and test datasets
        
        Args:
            train_dataset_path (str): Path to training HDF5 dataset
            test_dataset_path (str): Path to testing HDF5 dataset (if None, will split train_dataset)
            data_percentage (float): Percentage of data to use (0.0 to 1.0)
            stratified (bool): Whether to use stratified sampling
            samples_per_class (int): Number of samples per class to select
            combine_am (bool): Whether to combine AM-related modulations (AM-DSB, AM-SSB, ASK) into one class
            random_state (int): Random seed for reproducibility
        """
        self.train_dataset_path = train_dataset_path
        self.test_dataset_path = test_dataset_path
        self.data_percentage = data_percentage
        self.stratified = stratified
        self.samples_per_class = samples_per_class
        self.combine_am = combine_am
        self.random_state = random_state
        
        # Initialize data containers
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_train_encoded = None
        self.y_test_encoded = None
        self.class_names = None
        self.label_encoder = LabelEncoder()
        
        # Configure logging
        self.logger = logging.getLogger('src.data_loader')
        
        # Define all possible signal classes
        self.all_signal_classes = [
            # Existing classes
            'AM-DSB', 'AM-SSB', 'ASK', 'BPSK', 'FMCW', 
            'PULSED_Air-Ground-MTI', 'PULSED_Airborne-detection',
            'PULSED_Airborne-range', 'PULSED_Ground mapping',
            # New classes
            'LTE', '5G_NR', 'WiFi', 'ITS-G5', 'C-V2X_PC5'
        ]
        
        # Mapping of numeric labels to class names for the new technologies dataset
        self.new_tech_label_mapping = {
            0: 'LTE',
            1: '5G_NR',
            2: 'WiFi',
            3: 'ITS-G5',
            4: 'C-V2X_PC5'
        }
        
        # Mapping of center frequencies by class (in GHz)
        self.frequency_mapping = {
            # Traditional signals - 2.45 GHz
            'AM-DSB': 2.45,
            'AM-SSB': 2.45,
            'ASK': 2.45,
            'BPSK': 2.45,
            'FMCW': 2.45,
            'PULSED_Air-Ground-MTI': 2.45,
            'PULSED_Airborne-detection': 2.45,
            'PULSED_Airborne-range': 2.45,
            'PULSED_Ground mapping': 2.45,
            'AM_combined': 2.45,  # For when AM signals are combined
            
            # New technologies - 5.9 GHz (except WiFi)
            'LTE': 5.9,
            '5G_NR': 5.9,
            'WiFi': 3.7,  # Average between 2.4 and 5 GHz
            'ITS-G5': 5.9,
            'C-V2X_PC5': 5.9
        }
        
        # Additional frequency information for WiFi (multiple bands)
        self.wifi_frequencies = {
            '2.4_band': 2.4,
            '5_band': 5.0
        }
        
        # Log frequency mapping information
        self.logger.info("Central frequency mapping initialized:")
        for class_name, freq in self.frequency_mapping.items():
            self.logger.info(f"  {class_name}: {freq} GHz")
        
    def _group_modulations(self, labels):
        """
        Group signals based on configuration
        
        Args:
            labels (numpy.ndarray): Original labels
            
        Returns:
            numpy.ndarray: Modified labels with grouped signals
        """
        # Create a copy of labels to modify
        new_labels = labels.copy()
        
        # Group AM-related signals if requested
        if self.combine_am:
            am_types = ['AM-DSB', 'AM-SSB', 'ASK']
            for i, label in enumerate(new_labels):
                for am_type in am_types:
                    if am_type in label:
                        new_labels[i] = 'AM_combined'
                        break
        
        # Group mobile signals if requested
        if hasattr(self, 'combine_mobile') and self.combine_mobile:
            mobile_types = ['LTE', '5G_NR', 'WiFi']
            for i, label in enumerate(new_labels):
                for mobile_type in mobile_types:
                    if mobile_type in label:
                        new_labels[i] = 'MOBILE_combined'
                        break
        
        # Group vehicular signals if requested
        if hasattr(self, 'combine_vehicular') and self.combine_vehicular:
            vehicular_types = ['ITS-G5', 'C-V2X_PC5']
            for i, label in enumerate(new_labels):
                for vehicular_type in vehicular_types:
                    if vehicular_type in label:
                        new_labels[i] = 'VEHICULAR_combined'
                        break
        
        return new_labels
    
    def _process_signal(self, signal, signal_class=None, target_size=1760):
        """
        Process a single signal with normalization, spectrogram, wavelet, frequency features, and central frequency
        Args:
            signal (numpy.ndarray): Raw signal data
            signal_class (str): Class name of the signal (for frequency information)
            target_size (int): Target size for the feature vector
        Returns:
            numpy.ndarray: Feature vector (spectrogram + wavelet + frequency + central_freq)
        """
        try:
            # Ensure signal is a numpy array and 1D
            if np.isscalar(signal):
                signal = np.array([signal])
            signal = signal.flatten()  # Ensure 1D
            
            # Normalize signal
            signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
            
            # Spectrogram
            f, t, Sxx = scipy.signal.spectrogram(signal, nperseg=64, noverlap=32)
            Sxx = np.abs(Sxx)
            Sxx = (Sxx - np.mean(Sxx)) / (np.std(Sxx) + 1e-8)
            Sxx = Sxx[..., np.newaxis]  # (freq, time, 1)
            
            # Wavelet features (using Daubechies 4, level 3)
            coeffs = pywt.wavedec(signal, 'db4', level=3)
            wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
            
            # Frequency: FFT and statistics
            fft_vals = np.abs(np.fft.fft(signal))
            fft_vals = fft_vals[:len(fft_vals)//2]  # Only positive frequencies
            fft_stats = np.array([
                np.mean(fft_vals),
                np.std(fft_vals),
                np.max(fft_vals),
                np.median(fft_vals),
                np.sum(fft_vals > 0.5 * np.max(fft_vals)),  # Number of high peaks
                np.sum(fft_vals),
            ])
            
            # Central frequency features
            central_freq_features = self._get_central_frequency_features(signal_class)
            
            # Concatenate everything into a single feature vector (excluding frequency features for now)
            spec_flat = Sxx.flatten()
            features_without_freq = np.concatenate([spec_flat, wavelet_feats, fft_stats])
            
            # Log feature vector composition for first signal
            if not hasattr(self, '_logged_feature_composition'):
                self._logged_feature_composition = True
                self.logger.info(f"Feature vector composition:")
                self.logger.info(f"  - Spectrogram features: {len(spec_flat)}")
                self.logger.info(f"  - Wavelet features: {len(wavelet_feats)}")
                self.logger.info(f"  - FFT statistics: {len(fft_stats)}")
                self.logger.info(f"  - Central frequency features: {len(central_freq_features)}")
                self.logger.info(f"  - Total features (without freq): {len(features_without_freq)}")
            
            # Calculate space for frequency features
            freq_size = len(central_freq_features)
            available_space = target_size - freq_size
            
            # Adjust main features to fit in available space
            if len(features_without_freq) < available_space:
                # Pad with zeros if smaller
                features_without_freq = np.pad(features_without_freq, (0, available_space - len(features_without_freq)))
            else:
                # Truncate if larger
                features_without_freq = features_without_freq[:available_space]
            
            # Concatenate main features with frequency features at the end
            features = np.concatenate([features_without_freq, central_freq_features])
            
            # Verify final size
            assert len(features) == target_size, f"Feature vector size mismatch: {len(features)} != {target_size}"
            
            return features
            
        except Exception as e:
            self.logger.error(f"Error processing signal: {str(e)}")
            raise
    
    def _get_central_frequency_features(self, signal_class):
        """
        Get central frequency features for a given signal class
        
        Args:
            signal_class (str): Class name of the signal
            
        Returns:
            numpy.ndarray: Central frequency features
        """
        if signal_class is None:
            # Default features if class is unknown
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        
        # Get central frequency
        central_freq = self.frequency_mapping.get(signal_class, 0.0)
        
        # Normalize frequency to [0, 1] range (assuming max frequency is 6 GHz)
        normalized_freq = central_freq / 6.0
        
        # Create frequency-based features
        freq_features = np.array([
            normalized_freq,  # Normalized central frequency
            central_freq,     # Raw central frequency
            np.sin(2 * np.pi * normalized_freq),  # Sinusoidal encoding
            np.cos(2 * np.pi * normalized_freq),  # Cosinusoidal encoding
            1.0 if central_freq > 3.0 else 0.0    # High frequency indicator (>3 GHz)
        ])
        
        # Log frequency features for first few signals of each class
        if hasattr(self, '_logged_classes') and signal_class not in self._logged_classes:
            if not hasattr(self, '_logged_classes'):
                self._logged_classes = set()
            self._logged_classes.add(signal_class)
            self.logger.info(f"Frequency features for {signal_class}: {freq_features}")
        
        return freq_features
    
    def _load_from_hdf5(self, file_path):
        """
        Load data from an HDF5 file
        
        Args:
            file_path (str): Path to HDF5 file
            
        Returns:
            tuple: (X, y) - Features and labels
        """
        self.logger.info(f"Loading data from {file_path}")
        try:
            with h5py.File(file_path, 'r') as f:
                all_keys = list(f.keys())
                self.logger.info(f"Total keys in the HDF5 file: {len(all_keys)}")
                
                # Load traditional signal data
                X_traditional = []
                y_traditional = []
                
                # Mapping of PULSED signal types
                pulsed_mapping = {
                    'Ground mapping': 'PULSED_Ground mapping',
                    'Air-Ground-MTI': 'PULSED_Air-Ground-MTI',
                    'Airborne-detection': 'PULSED_Airborne-detection',
                    'Airborne-range': 'PULSED_Airborne-range'
                }
                
                # Group keys by signal type
                class_map = {}
                for k in all_keys:
                    try:
                        if k in ['mat_X', 'mat_X_label']:
                            continue
                        if isinstance(k, str) and k.startswith('hdf5_'):
                            k_str = k[5:]
                            k_tuple = eval(k_str)
                            signal_type = k_tuple[0]
                            signal_subtype = k_tuple[1] if len(k_tuple) > 1 else ''
                            
                            # Determine signal class
                            if signal_type == 'PULSED':
                                # For PULSED signals, use subtype to determine class
                                if signal_subtype in pulsed_mapping:
                                    class_name = pulsed_mapping[signal_subtype]
                                    if class_name not in class_map:
                                        class_map[class_name] = []
                                    class_map[class_name].append(k)
                            else:
                                # For other signals, use type directly
                                if signal_type not in class_map:
                                    class_map[signal_type] = []
                                class_map[signal_type].append(k)
                    except Exception as e:
                        self.logger.warning(f"Could not parse key {k}: {str(e)}")
                        continue
                
                # Show signal count by class
                self.logger.info("\nSignals found by class:")
                for cls, keys in class_map.items():
                    self.logger.info(f"{cls}: {len(keys)} signals")
                    if len(keys) > 0:
                        self.logger.info(f"Example key for {cls}: {keys[0]}")
                
                # Select traditional signal samples
                am_types = ['AM-DSB', 'AM-SSB', 'ASK']
                pulsed_types = list(pulsed_mapping.values())
                
                # Balanceo estricto: encontrar el mínimo número de muestras entre todas las clases
                class_counts = {k: len(v) for k, v in class_map.items() if len(v) > 0}
                min_samples = min(min(self.samples_per_class, min(class_counts.values())), min(class_counts.values()))
                
                for signal_type, key_list in class_map.items():
                    if len(key_list) > 0:
                        np.random.seed(self.random_state)
                        selected_keys = np.random.choice(
                            key_list, 
                            size=min_samples, 
                            replace=False
                        )
                        for k in selected_keys:
                            try:
                                signal = f[k][()]
                                if len(signal.shape) > 1:
                                    signal = signal.flatten()
                                processed_signal = self._process_signal(signal, signal_class=signal_type, target_size=1760)
                                # Group AM
                                if signal_type in am_types:
                                    y_label = 'AM_combined'
                                else:
                                    y_label = signal_type
                                y_traditional.append(y_label)
                                X_traditional.append(processed_signal)
                            except Exception as e:
                                self.logger.warning(f"Error processing signal {k}: {str(e)}")
                                continue
                
                # Load new technology data
                X_new_tech = []
                y_new_tech = []
                
                if 'mat_X' in f and 'mat_X_label' in f:
                    X_new_tech = f['mat_X'][:].T
                    y_new_tech = f['mat_X_label'][:].flatten()
                    
                    # Convert numeric labels to class names
                    y_new_tech = np.array([self.new_tech_label_mapping[label] for label in y_new_tech])
                    
                    self.logger.info(f"Loaded {len(X_new_tech)} samples from new technology dataset")
                
                # Convert lists to arrays
                X_traditional = np.array(X_traditional) if len(X_traditional) > 0 else np.array([])
                y_traditional = np.array(y_traditional) if len(y_traditional) > 0 else np.array([])
                
                # Combine both datasets
                X = np.vstack([X_traditional, X_new_tech]) if len(X_traditional) > 0 and len(X_new_tech) > 0 else \
                    X_traditional if len(X_traditional) > 0 else \
                    X_new_tech
                
                y = np.concatenate([y_traditional, y_new_tech]) if len(y_traditional) > 0 and len(y_new_tech) > 0 else \
                    y_traditional if len(y_traditional) > 0 else \
                    y_new_tech
                
                # Show class distribution
                class_counts = Counter(y)
                self.logger.info("\nFinal class distribution:")
                for cls, count in sorted(class_counts.items()):
                    self.logger.info(f"{cls}: {count} samples")
                
                return X, y
                
        except Exception as e:
            self.logger.error(f"Error loading dataset: {str(e)}")
            raise
    
    def load_data(self):
        """
        Load and preprocess data from HDF5 files
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        # Load training data
        X, y = self._load_from_hdf5(self.train_dataset_path)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.class_names = self.label_encoder.classes_
        
        if self.test_dataset_path is not None:
            # Load separate test data
            X_test, y_test = self._load_from_hdf5(self.test_dataset_path)
            
            # Transform test labels using the same encoder
            y_test_encoded = self.label_encoder.transform(y_test)
            
            # Store data
            self.X_train, self.y_train = X, y
            self.X_test, self.y_test = X_test, y_test
            self.y_train_encoded = y_encoded
            self.y_test_encoded = y_test_encoded
            
        else:
            # Split data into train and test sets
            self.logger.info("Splitting data into train and test sets")
            X_train, X_test, y_train_encoded, y_test_encoded = train_test_split(
                X, y_encoded,
                test_size=0.2,
                random_state=self.random_state,
                stratify=y_encoded if self.stratified else None
            )
            
            # Get original labels
            y_train = self.label_encoder.inverse_transform(y_train_encoded)
            y_test = self.label_encoder.inverse_transform(y_test_encoded)
            
            # Store data
            self.X_train, self.y_train = X_train, y_train
            self.X_test, self.y_test = X_test, y_test
            self.y_train_encoded = y_train_encoded
            self.y_test_encoded = y_test_encoded
            # Print distribution of classes in train and test
            self.logger.info(f"Train class distribution: {Counter(y_train)}")
            self.logger.info(f"Test class distribution: {Counter(y_test)}")
        
        self.logger.info(f"X_train shape: {self.X_train.shape}")
        self.logger.info(f"X_test shape: {self.X_test.shape}")
        self.logger.info(f"Number of classes: {len(self.class_names)}")
        self.logger.info(f"Class names: {self.class_names}")
        
        return self.X_train, self.X_test, self.y_train_encoded, self.y_test_encoded
    
    def get_class_names(self):
        """
        Get list of class names
        
        Returns:
            list: Class names
        """
        return self.class_names