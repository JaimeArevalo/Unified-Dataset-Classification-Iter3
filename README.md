# Unified Dataset Signal Classification

This project implements an advanced signal classification system that combines traditional radar signals with modern communication technologies. The system is designed to identify and classify multiple types of signals, ranging from traditional AM modulations to modern technologies like 5G NR and C-V2X.

## Signal Classes

The system handles three main groups of signals:

### 1. Traditional Communication Signals
- **AM_combined**: Combination of AM signals including:
  - AM-DSB (Double Sideband)
  - AM-SSB (Single Sideband)
  - ASK (Amplitude Shift Keying)
- **BPSK**: Binary Phase Shift Keying
- **FMCW**: Frequency-Modulated Continuous Wave

### 2. PULSED Signals (Radar)
- **PULSED_Air-Ground-MTI**: Moving Target Indication for air-to-ground detection
- **PULSED_Airborne-detection**: Target detection from airborne platforms
- **PULSED_Airborne-range**: Range measurement from airborne platforms
- **PULSED_Ground mapping**: Terrain mapping

### 3. New Technologies
- **5G_NR**: Fifth generation mobile technology (New Radio)
- **LTE**: Long Term Evolution (4G)
- **WiFi**: Wireless Fidelity
- **ITS-G5**: Intelligent Transport Systems (5.9 GHz)
- **C-V2X_PC5**: Cellular Vehicle-to-Everything (PC5 Interface)

## Detailed Class Distribution

| Signal Type | Class Name | Description | Sample Count |
|------------|------------|-------------|--------------|
| **Traditional** | | | |
| | AM-DSB | Double Sideband Amplitude Modulation | 63,000 |
| | AM-SSB | Single Sideband Amplitude Modulation | 63,000 |
| | ASK | Amplitude Shift Keying | 63,000 |
| | BPSK | Binary Phase Shift Keying | 63,000 |
| | FMCW | Frequency-Modulated Continuous Wave | 63,000 |
| **PULSED** | | | |
| | PULSED_Air-Ground-MTI | Moving Target Indication | 63,000 |
| | PULSED_Airborne-detection | Target Detection | 63,000 |
| | PULSED_Airborne-range | Range Measurement | 63,000 |
| | PULSED_Ground mapping | Terrain Mapping | 63,000 |
| **New Technologies** | | | |
| | LTE | Long Term Evolution (4G) | 18,500 |
| | 5G_NR | Fifth Generation New Radio | 18,500 |
| | WiFi | Wireless Fidelity | 18,500 |
| | ITS-G5 | Intelligent Transport Systems | 18,500 |
| | C-V2X_PC5 | Cellular Vehicle-to-Everything | 18,500 |

### Dataset Summary
- **Traditional Signals**: 315,000 muestras (63,000 por clase)
- **PULSED Signals**: 252,000 muestras (63,000 por clase)
- **New Technologies**: 92,500 muestras (18,500 por clase)
- **Total Dataset**: 659,500 muestras

Note: Las señales de nuevas tecnologías están almacenadas en formato matricial (mat_X y mat_X_label) con 1,760 características por muestra. El sistema está diseñado para manejar muestreo balanceado de hasta 20,000 muestras por clase durante el entrenamiento.

## Dataset Structure

The unified dataset (`dataset_unificado.hdf5`) contains two types of data structures:

### 1. Traditional and PULSED Signals
```
hdf5_('TYPE', 'SUBTYPE', 'PARAMETER1', 'PARAMETER2')
```
Example: `hdf5_('PULSED', 'Ground mapping', '8', '6724')`

### 2. New Technologies
- **mat_X**: Feature matrix (samples × 1760)
- **mat_X_label**: Numeric labels (0-4):
  - 0: LTE
  - 1: 5G_NR
  - 2: WiFi
  - 3: ITS-G5
  - 4: C-V2X_PC5

## System Features

- **Unified Processing**: Feature normalization to 1760 dimensions for all signals
- **Intelligent Combination**: Fusion of traditional signals and new technologies
- **Class Balancing**: Balanced sampling with up to 20,000 samples per class
- **Adaptive Architecture**: CNN with attention mechanisms for signal-specific features

## Installation

1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd Unified-Dataset-Classification
   ```

2. Create and activate virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Project Structure

```
Unified-Dataset-Classification/
├── src/                      # Source code directory
│   ├── __init__.py
│   ├── data_loader.py       # Data loading and preprocessing
│   ├── model.py             # Main model architecture
│   ├── model_alternative.py # Alternative model implementations
│   ├── train.py             # Training pipeline
│   └── utils.py             # Utility functions
│
├── scripts/                  # Utility scripts
│   └── analyze_hdf5.py      # Dataset analysis tool
│
├── results/                  # Output directory
│   ├── logs/                # Training logs
│   ├── models/              # Saved models
│   └── plots/               # Generated plots
│
├── main.py                  # Main entry point
├── requirements.txt         # Project dependencies
├── logging.conf            # Logging configuration
└── README.md               # Project documentation
```

### Key Components

- **src/data_loader.py**: Handles data loading, preprocessing, and feature extraction for all signal types
- **src/model.py**: Implements the main CNN architecture with attention mechanisms
- **src/train.py**: Contains the training pipeline and evaluation metrics
- **src/utils.py**: Provides utility functions for logging, visualization, and metrics
- **scripts/analyze_hdf5.py**: Tool for analyzing dataset structure and statistics
- **main.py**: Entry point for training and evaluation

## Usage

### Basic Training
```bash
python main.py --train_dataset /path/to/dataset_unificado.hdf5 --combine_am --samples_per_class 20000 --batch_size 64 --epochs 30
```

### Command Line Options

#### Dataset Options
- `--train_dataset`: Path to unified HDF5 dataset (required)
- `--test_dataset`: Path to test dataset (optional)
- `--data_percentage`: Percentage of data to use (default: 1.0)
- `--samples_per_class`: Number of samples per class (default: 20000)

#### Training Options
- `--combine_am`: Combine AM signals into one class
- `--batch_size`: Batch size (default: 64)
- `--epochs`: Number of epochs (default: 30)
- `--use_class_weights`: Use class weights for balancing
- `--use_early_stopping`: Enable early stopping

## Results Visualization

The system automatically generates visualizations in the `results/` directory:

- **Confusion Matrix**: Detailed visualization of classification between all classes
- **Training Curves**: Accuracy and loss during training
- **Group Analysis**: Specific metrics for each signal group
- **Class Distribution**: Visualization of class balance in the dataset

## Evaluation Metrics

The system evaluates:
- Per-class and global accuracy
- Detailed confusion matrix
- F1-Score for each signal type
- Specific confusion analysis between similar groups

## Model Architecture

The classification model includes:
- **Feature Extraction**: Advanced signal processing with frequency domain and wavelet features
- **Attention Mechanisms**: Channel and spatial attention for better signal discrimination
- **Class Balancing**: Intelligent sampling and weighting for balanced performance
- **Early Stopping**: Prevents overfitting while ensuring optimal performance

## Contributions

Contributions are welcome. Please ensure:
1. Maintain compatibility with both signal types
2. Document any changes in data format
3. Update tests as needed

## License

MIT License