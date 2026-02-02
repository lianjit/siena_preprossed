
"""
Siena Preprocessing Step 1: Signal Processing (Signal Generation)
==========================================================
Function: 
1. Read raw EDF files
2. Standardize channels (19 Channels)
3. Filtering (0.5-70Hz)
4. Resampling (200Hz)
5. Z-Score Normalization (Per-Recording)
6. Save as .npy files (continuous signals)

Output: {OUTPUT_PATH}/signals/{filename}.npy
"""

import os
import glob
import numpy as np
import mne
import re
import warnings
import argparse
from concurrent.futures import ProcessPoolExecutor

mne.set_log_level('WARNING')
warnings.filterwarnings('ignore')

# ==================== Default Constants ====================
TARGET_SFREQ = 200
TARGET_CHANNELS = [
    'FP1', 'FP2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 
    'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
    'Fz', 'Cz', 'Pz'
]

CHANNEL_MAPPING = {
    'EEG FP1': 'FP1', 'FP1-REF': 'FP1', 'FP1': 'FP1',
    'EEG FP2': 'FP2', 'FP2-REF': 'FP2', 'FP2': 'FP2',
    'EEG F7': 'F7',   'F7-REF': 'F7',   'F7': 'F7',
    'EEG F8': 'F8',   'F8-REF': 'F8',   'F8': 'F8',
    'EEG T3': 'T7',   'T3-REF': 'T7',   'T3': 'T7', 'T7': 'T7', 'EEG T7': 'T7',
    'EEG T4': 'T8',   'T4-REF': 'T8',   'T4': 'T8', 'T8': 'T8', 'EEG T8': 'T8',
    'EEG T5': 'P7',   'T5-REF': 'P7',   'T5': 'P7', 'P7': 'P7', 'EEG P7': 'P7',
    'EEG T6': 'P8',   'T6-REF': 'P8',   'T6': 'P8', 'P8': 'P8', 'EEG P8': 'P8',
    'EEG F3': 'F3',   'F3-REF': 'F3',   'F3': 'F3',
    'EEG F4': 'F4',   'F4-REF': 'F4',   'F4': 'F4',
    'EEG C3': 'C3',   'C3-REF': 'C3',   'C3': 'C3',
    'EEG C4': 'C4',   'C4-REF': 'C4',   'C4': 'C4',
    'EEG P3': 'P3',   'P3-REF': 'P3',   'P3': 'P3',
    'EEG P4': 'P4',   'P4-REF': 'P4',   'P4': 'P4',
    'EEG O1': 'O1',   'O1-REF': 'O1',   'O1': 'O1',
    'EEG O2': 'O2',   'O2-REF': 'O2',   'O2': 'O2',
    'EEG FZ': 'Fz',   'FZ-REF': 'Fz',   'FZ': 'Fz',
    'EEG CZ': 'Cz',   'CZ-REF': 'Cz',   'CZ': 'Cz',
    'EEG PZ': 'Pz',   'PZ-REF': 'Pz',   'PZ': 'Pz',
}

# ==================== Blacklist & Special Rules ====================
# Files that should be excluded due to quality or consistency issues
BLACKLIST_FILES = {
    # Format: {filename_base: "Reason"}
    "PN00-3": "Time Travel / Invalid End Time", 
}

# Minimum valid duration (minutes)
MIN_DURATION_MINUTES = 10 

def ensure_dir(path):
    """Ensure that the directory exists."""
    if not os.path.exists(path):
        os.makedirs(path)

def get_patient_id(filename):
    """Extract patient ID (e.g., PN01) from filename."""
    match = re.search(r'(PN\d+)', filename, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None

def get_channel_mapping(current_channels):
    """Map recording-specific channel names to standardized names."""
    mapping = {}
    for ch in current_channels:
        ch_upper = ch.upper().strip()
        if ch_upper in CHANNEL_MAPPING:
            mapping[ch] = CHANNEL_MAPPING[ch_upper]
        else:
            clean_name = ch_upper.replace('EEG', '').replace('REF', '').replace('-', '').strip()
            if clean_name in TARGET_CHANNELS:
                mapping[ch] = clean_name
    return mapping

def process_file(edf_path, output_dir):
    """
    Process a single EDF file: 
    Filter, resample, normalize, and save as .npy.
    """
    filename = os.path.basename(edf_path)
    file_base = os.path.splitext(filename)[0]
    npy_path = os.path.join(output_dir, f"{file_base}.npy")

    # 1. Blacklist check
    if file_base in BLACKLIST_FILES:
        print(f"  [Skip] Blacklisted {filename}: {BLACKLIST_FILES[file_base]}")
        return

    if os.path.exists(npy_path):
        print(f"  [Skip] {filename} already processed.")
        return

    try:
        # Preload=True is safer for resampling but consumes more RAM
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        
        # 2. Duration check
        duration_min = raw.n_times / raw.info['sfreq'] / 60.0
        if duration_min < MIN_DURATION_MINUTES:
             print(f"  [Skip] {filename} too short ({duration_min:.1f} min < {MIN_DURATION_MINUTES} min).")
             return

        rename_map = get_channel_mapping(raw.ch_names)
        raw.rename_channels(rename_map)
        
        # 3. Channel consistency check
        missing = [ch for ch in TARGET_CHANNELS if ch not in raw.ch_names]
        if missing:
            print(f"  [Skip] {filename} missing target channels: {missing}")
            return
            
        raw.pick_channels(TARGET_CHANNELS, ordered=True)
        raw.notch_filter(freqs=50.0, verbose=False) # Siena is Europe (50Hz)
        raw.filter(l_freq=0.5, h_freq=70.0, verbose=False)
        
        # 4. Resampling
        raw.resample(TARGET_SFREQ, npad="auto")
        
        # 5. Z-Score Normalization
        data = raw.get_data().astype(np.float32)
        if not np.isfinite(data).all():
             print(f"  [Skip] {filename} contains NaN or Inf values after processing.")
             return

        file_mean = np.mean(data, axis=1, keepdims=True)
        file_std = np.std(data, axis=1, keepdims=True)
        file_std[file_std == 0] = 1.0 # Avoid division by zero
        data = (data - file_mean) / file_std
        
        np.save(npy_path, data)
        print(f"  -> Processed {filename} shape={data.shape}")

    except Exception as e:
        print(f"  [Fail] {filename}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Step 1: Signal Processing (.edf -> .npy)")
    parser.add_argument("--raw_path", type=str, required=True, help="Path to raw Siena dataset (EDF files)")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save processed .npy signals")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    args = parser.parse_args()

    signals_dir = os.path.join(args.output_path, "signals")
    ensure_dir(signals_dir)
    
    print(f"Scanning for EDF files in {args.raw_path}...")
    all_edfs = glob.glob(os.path.join(args.raw_path, "**", "*.edf"), recursive=True)
    siena_edfs = sorted(list(set([f for f in all_edfs if get_patient_id(os.path.basename(f))])))
    
    print(f"Found {len(siena_edfs)} valid Siena recording files.")
    
    # Use ProcessPoolExecutor for CPU-intensive signal processing
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for edf in siena_edfs:
             executor.submit(process_file, edf, signals_dir)
             
    print("\nSignal processing complete.")

if __name__ == "__main__":
    main()
