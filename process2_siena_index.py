
"""
Siena Preprocessing Step 2: Index Generation - Global Timeline Optimized
==============================================================================
Function: 
1. Read .npy signal files generated in Step 1
2. Build Global Timeline based on label files (.txt)
3. Generate slice indices with zone markings (pure_normal/ictal/gray)
4. Fix buffer issues across file boundaries

Optimization:
- Buffer shortened to 1h (literature supported)
- Introduced global timeline to handles multi-day and cross-file logic
- Eliminated zone jumps at file boundaries
"""

import os
import glob
import numpy as np
import re
import csv
import sys
import argparse
from collections import Counter
from datetime import datetime, timedelta
import random

# ==================== Core Hyperparameters ====================
WINDOW_SIZE_SEC = 10       # Window length (seconds)
TARGET_SFREQ = 200         # Target sampling frequency (Hz)

STRIDE_NORMAL = 10         # Stride for normal samples (seconds) -> 0% overlap
STRIDE_ICTAL = 5           # Stride for ictal samples (seconds) -> 50% overlap (Data Augmentation)

# Safety buffer: normal samples must be at least 1 hour away from any seizure
NORMAL_BUFFER_HOURS = 1.0          
MAX_NORMAL_HOURS_PER_PATIENT = 5.0 # Limit for training data per patient

LABEL_NORMAL = 0
LABEL_ICTAL = 1

MULTI_SCALE_NORMAL = False 

# ==================== Dataset Split (Subject-Independent) ====================
TEST_PATS  = ["PN16", "PN17"]   
VAL_PATS   = ["PN09", "PN13"]   
TRAIN_PATS = [                  
    "PN00", "PN01", "PN03", "PN05", "PN06",
    "PN07", "PN10", "PN11", "PN12", "PN14"
]

# ==================== Helper Functions ====================

def ensure_dir(path):
    """Ensure directory exists."""
    if not os.path.exists(path):
        os.makedirs(path)

def parse_siena_time_str(t_str):
    """Parse time string from Siena label files."""
    t_str = t_str.strip()
    t_str = t_str.replace(' ', '') # Handle typos like '1 6.49.25'
    t_str = t_str.replace('.', ':')
    try:
        return datetime.strptime(t_str, "%H:%M:%S")
    except ValueError:
        return None

def calc_seconds_offset(reg_start_dt, target_dt):
    """Calculate seconds between two time points, handling 24h wrap-around."""
    if reg_start_dt is None or target_dt is None:
        return None
    diff = (target_dt - reg_start_dt).total_seconds()
    if diff < 0:
        diff += 24 * 3600
    return int(diff)

def get_patient_id(filename):
    """Extract patient ID from filename."""
    match = re.search(r'(PN\d+)', filename, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None

def build_patient_global_timeline(patient_id, raw_data_path):
    """
    Read Siena label files (PNxx.txt) and build a global timeline.
    Returns:
      file_map: {filename_base: {'abs_start': dt, 'abs_end': dt, 'local_seizures': []}}
      global_seizures: list of (abs_start_dt, abs_end_dt)
    """
    txt_candidates = [
        os.path.join(raw_data_path, patient_id, f"{patient_id}.txt"),
        os.path.join(raw_data_path, patient_id, f"{patient_id}-info.txt"),
    ]
    txt_path = None
    for p in txt_candidates:
        if os.path.exists(p):
            txt_path = p
            break
            
    if not txt_path:
        pat_dir = os.path.join(raw_data_path, patient_id)
        if os.path.exists(pat_dir):
            for f in os.listdir(pat_dir):
                if f.endswith(".txt") and patient_id in f:
                    txt_path = os.path.join(pat_dir, f)
                    break
    
    if not txt_path:
        print(f"  [Warning] No label file found for {patient_id}")
        return {}, []

    try:
        with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception as e:
        print(f"  [Error] Reading {txt_path}: {e}")
        return {}, []

    lines = content.split('\n')
    file_map = {}
    global_seizures = []
    blocks = []
    current_block = {}
    
    for line in lines:
        line_l = line.strip().lower()
        if not line_l: continue
        
        if "file name" in line_l:
            if current_block.get('filename'):
                blocks.append(current_block)
            parts = line.strip().split(':', 1)
            fname = parts[1].strip()
            # Normalize filename
            fname = fname.replace('PNO', 'PN0').replace('pno', 'pn0')
            if fname.lower().endswith('.edf'):
                fname = os.path.splitext(fname)[0]
            current_block = {'filename': fname, 'seizures': [], 'start_time': None, 'end_time': None}
                
        elif "registration start" in line_l:
            parts = line.split(':', 1)
            if len(parts) > 1:
                current_block['start_time'] = parse_siena_time_str(parts[1])
                
        elif "registration end" in line_l:
            parts = line.split(':', 1)
            if len(parts) > 1:
                current_block['end_time'] = parse_siena_time_str(parts[1])
                
        elif "seizure start" in line_l or ("start time" in line_l and "registration" not in line_l):
            parts = line.split(':', 1)
            if len(parts) > 1:
                current_block['seizures'].append({'start': parse_siena_time_str(parts[1]), 'end': None})
                
        elif "seizure end" in line_l or ("end time" in line_l and "registration" not in line_l):
            parts = line.split(':', 1)
            if len(parts) > 1 and current_block.get('seizures'):
                if current_block['seizures'][-1]['end'] is None:
                    current_block['seizures'][-1]['end'] = parse_siena_time_str(parts[1])
    
    if current_block.get('filename'):
        blocks.append(current_block)

    # Merge duplicate blocks
    merged_blocks = []
    seen_files = {} 
    for b in blocks:
        fname = b['filename']
        if fname in seen_files:
            idx = seen_files[fname]
            existing_b = merged_blocks[idx]
            if existing_b['start_time'] is None: existing_b['start_time'] = b['start_time']
            if existing_b['end_time'] is None: existing_b['end_time'] = b['end_time']
            existing_b['seizures'].extend(b['seizures'])
        else:
            seen_files[fname] = len(merged_blocks)
            merged_blocks.append(b)
            
    # Build Global Timeline
    current_day_offset = 0
    day_time_ranges = {}  
    
    for block in merged_blocks:
        start_t = block['start_time']
        end_t = block['end_time']
        if not start_t: continue
        
        file_end_t = end_t if end_t else start_t 
        
        # Overlap check for multi-day recordings
        def check_overlap(existing_ranges, new_start, new_end):
            for (ex_start, ex_end) in existing_ranges:
                if ex_end < ex_start or new_end < new_start: return True
                if not (new_end <= ex_start or new_start >= ex_end): return True
            return False
        
        if current_day_offset in day_time_ranges:
            if check_overlap(day_time_ranges[current_day_offset], start_t, file_end_t):
                current_day_offset += 1
        
        if current_day_offset not in day_time_ranges:
            day_time_ranges[current_day_offset] = []
        day_time_ranges[current_day_offset].append((start_t, file_end_t))
        
        base_date = datetime(2000, 1, 1) + timedelta(days=current_day_offset)
        abs_start = base_date.replace(hour=start_t.hour, minute=start_t.minute, second=start_t.second)
        
        if end_t:
            if end_t < start_t:
                abs_end = (base_date + timedelta(days=1)).replace(hour=end_t.hour, minute=end_t.minute, second=end_t.second)
            else:
                abs_end = base_date.replace(hour=end_t.hour, minute=end_t.minute, second=end_t.second)
        else:
            abs_end = None
            
        local_seizures_sec = []
        for sz in block['seizures']:
            s_t, e_t = sz['start'], sz['end']
            if s_t and e_t:
                s_off = calc_seconds_offset(start_t, s_t)
                e_off = calc_seconds_offset(start_t, e_t)
                if s_off is not None and e_off is not None:
                     local_seizures_sec.append((s_off, e_off))
                     global_seizures.append((abs_start + timedelta(seconds=s_off), abs_start + timedelta(seconds=e_off)))
        
        file_map[block['filename']] = {'abs_start': abs_start, 'abs_end': abs_end, 'local_seizures': local_seizures_sec}

    global_seizures.sort()
    return file_map, global_seizures

def build_index_for_file(npy_path, file_info, global_seizures, mode='train'):
    """Generate slice indices for a single recording file."""
    filename = os.path.basename(npy_path) 
    if not file_info: return []
    
    try:
        data_shape = np.load(npy_path, mmap_mode='r').shape
        n_samples = data_shape[1] 
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return []
        
    abs_start_base = file_info['abs_start']
    local_seizures = file_info['local_seizures'] 
    
    entries = []
    start_idx = 0
    window_samples = int(WINDOW_SIZE_SEC * TARGET_SFREQ)
    stride_normal_samples = int(STRIDE_NORMAL * TARGET_SFREQ)
    stride_ictal_samples = int(STRIDE_ICTAL * TARGET_SFREQ)
    
    max_idx = n_samples - window_samples
    
    while start_idx <= max_idx:
        end_idx = start_idx + window_samples
        w_start_sec = start_idx / TARGET_SFREQ
        w_end_sec = (end_idx - 1) / TARGET_SFREQ
        w_abs_start = abs_start_base + timedelta(seconds=w_start_sec)
        w_abs_end = abs_start_base + timedelta(seconds=w_end_sec)
        
        is_ictal = False
        for (s, e) in local_seizures:
            if not (w_end_sec < s or w_start_sec > e):
                is_ictal = True
                break
        
        if is_ictal:
            entries.append({
                'filename': filename, 'start_index': start_idx, 'end_index': end_idx,
                'label': LABEL_ICTAL, 'scale': 1.0, 'zone': 'ictal'
            })
            start_idx += (stride_ictal_samples if mode == 'train' else stride_normal_samples)
        else:
            # Check Global Buffer
            is_in_gray_zone = False
            for s_dt, e_dt in global_seizures:
                gray_left = s_dt - timedelta(hours=NORMAL_BUFFER_HOURS)
                gray_right = e_dt + timedelta(hours=NORMAL_BUFFER_HOURS)
                if not (w_abs_end < gray_left or w_abs_start > gray_right):
                    is_in_gray_zone = True
                    break
            
            zone = 'gray' if is_in_gray_zone else 'pure_normal'
            
            if mode != 'train' or zone == 'pure_normal':
                entries.append({
                    'filename': filename, 'start_index': start_idx, 'end_index': end_idx,
                    'label': LABEL_NORMAL, 'scale': 1.0, 'zone': zone
                })
            start_idx += stride_normal_samples
            
    return entries

def main():
    parser = argparse.ArgumentParser(description="Step 2: Siena Index Construction")
    parser.add_argument("--raw_path", type=str, required=True, help="Path to raw Siena dataset")
    parser.add_argument("--output_path", type=str, required=True, help="Path where Step 1 results are saved")
    args = parser.parse_args()

    signals_dir = os.path.join(args.output_path, "signals")
    
    print("="*60)
    print(f"Params: Window={WINDOW_SIZE_SEC}s, Buffer={NORMAL_BUFFER_HOURS}h")
    print("="*60)
    
    if not os.path.exists(signals_dir):
        print(f"Error: Signals dir not found at {signals_dir}")
        return

    npy_files = sorted(glob.glob(os.path.join(signals_dir, "*.npy")))
    splits = {'train': TRAIN_PATS, 'val': VAL_PATS, 'test': TEST_PATS}
    csv_header = ['filename', 'start_index', 'end_index', 'label', 'scale', 'zone']
    total_stats = Counter()
    
    print("Building Patient Timelines...")
    patient_timelines = {} 
    all_pids = set(get_patient_id(os.path.basename(f)) for f in npy_files if get_patient_id(os.path.basename(f)))
        
    for pid in sorted(list(all_pids)):
        t_map, t_seizures = build_patient_global_timeline(pid, args.raw_path)
        if t_map: patient_timelines[pid] = (t_map, t_seizures)

    for split_name, patient_list in splits.items():
        print(f"\n[{split_name.upper()}] Processing...")
        split_dir = os.path.join(args.output_path, split_name)
        ensure_dir(split_dir)
        csv_path = os.path.join(split_dir, "index.csv")
        
        all_entries = []
        split_files = [f for f in npy_files if get_patient_id(os.path.basename(f)) in patient_list]
        
        # Group by Patient for quota management
        from collections import defaultdict
        patient_files_map = defaultdict(list)
        for f in split_files:
            patient_files_map[get_patient_id(os.path.basename(f))].append(f)
            
        idx_mode = 'train' if split_name == 'train' else 'eval'
        
        for pid in sorted(patient_files_map.keys()):
            file_map, global_seizures = patient_timelines.get(pid, ({}, []))
            normal_collected_sec = 0
            
            for npy_file in sorted(patient_files_map[pid]):
                base_name = os.path.splitext(os.path.basename(npy_file))[0]
                f_info = file_map.get(base_name)
                
                # Fuzzy matching for robust filename resolution
                if not f_info:
                    for k in file_map:
                        if k.lower() == base_name.lower() or base_name.lower().startswith(k.lower()):
                            f_info = file_map[k]
                            break
                
                if not f_info:
                    print(f"  [Warning] No timeline info for {base_name}. Skipping.")
                    continue
                            
                entries = build_index_for_file(npy_file, f_info, global_seizures, mode=idx_mode)
                
                if idx_mode == 'train':
                    kept = []
                    for e in entries:
                        if e['label'] == LABEL_ICTAL: kept.append(e)
                        elif normal_collected_sec < MAX_NORMAL_HOURS_PER_PATIENT * 3600:
                            kept.append(e)
                            normal_collected_sec += STRIDE_NORMAL
                    all_entries.extend(kept)
                else:
                    all_entries.extend(entries)
            
        n_norm = sum(1 for x in all_entries if x['label'] == LABEL_NORMAL)
        n_ictal = sum(1 for x in all_entries if x['label'] == LABEL_ICTAL)
        n_gray = sum(1 for x in all_entries if x.get('zone') == 'gray')
        total_stats[f"{split_name}_norm"], total_stats[f"{split_name}_ictal"] = n_norm, n_ictal
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_header)
            writer.writeheader()
            writer.writerows(all_entries)
        print(f"  > Saved {len(all_entries)} samples (Gray={n_gray}) to {csv_path}")

    print("\n" + "="*60 + "\nFinal Statistics")
    for split in ['train', 'val', 'test']:
        n, i = total_stats[f"{split}_norm"], total_stats[f"{split}_ictal"]
        total = n + i
        r = n / i if i > 0 else float('inf')
        print(f"{split.upper()}: Total={total}, Norm={n}, Ictal={i}, Ratio={r:.1f}:1")
    print("="*60)

if __name__ == "__main__":
    main()
