# Siena EEG Preprocessing Pipeline

This repository provides a standardized and robust preprocessing pipeline for the **Siena Scalp EEG Dataset**. It is designed for researchers working on seizure detection and prediction tasks, ensuring consistent data handling, signal quality, and objective dataset splitting.

## 🚀 Key Features

- **Standardized Signal Processing**: 
  - Automated channel mapping to a standardized 19-channel system (10-20 montage).
  - Filtering (0.5-70Hz) and Notch filtering (50Hz).
  - Resampling to 200Hz.
  - Per-recording Z-score normalization.
- **Global Timeline Synchronization**: 
  - Handles multi-day recordings and cross-file seizure events by building a continuous global timeline for each patient.
  - Resolves "Time Travel" and overlapping registration issues found in raw metadata.
- **Advanced Indexing System**:
  - Generates slice indices for training, validation, and testing.
  - **Subject-Independent Split**: Pre-configured splits to ensure no patient overlap between sets.
  - **Safety Buffer**: Implements a 1-hour "Gray Zone" around seizures to ensure pure interictal (normal) samples are truly separate from pre/post-ictal states.
  - **Data Augmentation**: Configurable stride for ictal samples to handle class imbalance.

## 📦 Installation

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install numpy mne argparse
```

## 🛠 Usage

The preprocessing is divided into two sequential steps.

### Step 1: Signal Processing
Converts raw `.edf` files into standardized `.npy` signal matrices.

```bash
python process1_siena_signals.py --raw_path /path/to/siena_dataset --output_path ./processed_data --workers 8
```

### Step 2: Index Generation
Builds the global timeline and generates CSV indices for training and evaluation.

```bash
python process2_siena_index.py --raw_path /path/to/siena_dataset --output_path ./processed_data
```

## 📁 Output Structure

The pipeline generates the following directory structure:

```text
processed_data/
├── signals/              # Standardized .npy files
│   ├── PN00-1.npy
│   └── ...
├── train/
│   └── index.csv         # Slice indices for training
├── val/
│   └── index.csv         # Slice indices for validation
└── test/
    └── index.csv         # Slice indices for testing
```

## 📊 Preprocessing Details

### Standardized Channels (19)
`FP1, FP2, F7, F8, T7, T8, P7, P8, F3, F4, C3, C4, P3, P4, O1, O2, Fz, Cz, Pz`

### Index CSV Format
- `filename`: Name of the `.npy` file.
- `start_index`: Start sample index of the window.
- `end_index`: End sample index of the window.
- `label`: `0` for Normal/Interictal, `1` for Ictal.
- `zone`: 
  - `pure_normal`: Clean interictal data (at least 1h away from seizures).
  - `ictal`: Data during a seizure.
  - `gray`: Data within the 1-hour buffer (excluded from training by default but available for evaluation).

## 📝 License
This project is open-sourced under the MIT License.

## 🙏 Acknowledgements
Special thanks to the creators of the Siena Scalp EEG Database and the `mne-python` maintainers.
