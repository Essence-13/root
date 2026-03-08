import os
import glob
import sys
import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt
import pickle

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = "Data"
OUTPUT_DIR = "Dataset"
SAMPLING_FREQ = 32        # Hz
WINDOW_SEC = 30           # 30-second windows
OVERLAP_SEC = 15          # 15-second overlap (50%)
LOWCUT = 0.17             # Lower bound of breathing frequency (Hz)
HIGHCUT = 0.40            # Upper bound of breathing frequency (Hz)
LINES_TO_SKIP = 10

# ==========================================
# 2. DIGITAL FILTERING (SciPy)
# ==========================================
def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Applies a Butterworth bandpass filter to retain breathing frequencies."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    
    # Handle any remaining NaNs before filtering to prevent array contamination
    data_clean = np.nan_to_num(data, nan=np.nanmean(data))
    y = filtfilt(b, a, data_clean)
    return y

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def find_file(directory, patterns):
    if isinstance(patterns, str):
        patterns = [patterns]
    for pattern in patterns:
        search_path = os.path.join(directory, pattern)
        files = glob.glob(search_path)
        if files:
            return files[0]
    return None

def load_annotations(filepath):
    parsed_data = []
    with open(filepath, 'r') as file:
        for _ in range(LINES_TO_SKIP):
            next(file, None) 
            
        for line in file:
            line = line.strip()
            if not line: continue
                
            parts = line.split(';')
            if len(parts) >= 3:
                time_part = parts[0].strip()
                label = parts[2].strip()
                
                try:
                    start_str, end_time_str = time_part.split('-')
                    start_dt = pd.to_datetime(start_str, format='%d.%m.%Y %H:%M:%S,%f')
                    
                    date_str = start_dt.strftime('%d.%m.%Y')
                    end_dt_str = f"{date_str} {end_time_str}"
                    end_dt = pd.to_datetime(end_dt_str, format='%d.%m.%Y %H:%M:%S,%f')
                    
                    if end_dt < start_dt:
                        end_dt += pd.Timedelta(days=1)
                        
                    parsed_data.append({'Start': start_dt, 'End': end_dt, 'Label': label})
                except Exception:
                    pass
    return pd.DataFrame(parsed_data)

# ==========================================
# 4. MAIN PIPELINE
# ==========================================
def process_participant(participant_dir):
    participant_name = os.path.basename(os.path.normpath(participant_dir))
    print(f"\nProcessing Participant: {participant_name}")
    
    # Locate files
    thorac_file = find_file(participant_dir, "Thorac*.txt")
    spo2_file = find_file(participant_dir, "SPO2*.txt")
    flow_file = find_file(participant_dir, ["Flow  -*.txt","Flow -*.txt", "Flow Signal*.txt", "Flow Nasal*.txt"])
    events_file = find_file(participant_dir, "Flow Events*.txt")
    
    if not all([thorac_file, spo2_file, flow_file, events_file]):
        print(f"Skipping {participant_name}: Missing required files.")
        return []

    # Load Signal Data
    df_thorac = pd.read_csv(thorac_file, sep=';', on_bad_lines="warn", skiprows=LINES_TO_SKIP, names=['DateTime','Thorac'])
    df_spo2 = pd.read_csv(spo2_file, sep=';', on_bad_lines="warn", skiprows=LINES_TO_SKIP, names=['DateTime','SpO2'])
    df_flow = pd.read_csv(flow_file, sep=';', on_bad_lines="warn", skiprows=LINES_TO_SKIP, names=['DateTime','Flow'])
    
    for df in [df_thorac, df_spo2, df_flow]:
        df['DateTime'] = pd.to_datetime(df['DateTime'], format='%d.%m.%Y %H:%M:%S,%f', errors='coerce')

    # Merge into a single timeline
    df = pd.merge(df_thorac, df_spo2, on='DateTime', how='outer')
    df = pd.merge(df, df_flow, on='DateTime', how='outer')
    df = df.sort_values(by='DateTime').set_index('DateTime')
    
    # Forward-fill gaps (crucial for SpO2's 4Hz sampling rate) and back-fill
    df = df.ffill().bfill()
    
    # Apply Bandpass Filter to Respiratory Signals
    print("Applying digital filters (0.17 - 0.4 Hz)...")
    df['Thorac_Filtered'] = butter_bandpass_filter(df['Thorac'].values, LOWCUT, HIGHCUT, SAMPLING_FREQ)
    df['Flow_Filtered'] = butter_bandpass_filter(df['Flow'].values, LOWCUT, HIGHCUT, SAMPLING_FREQ)
    
    # Load Annotations
    annot_df = load_annotations(events_file)
    
    # Window Extraction & Labeling
    window_samples = WINDOW_SEC * SAMPLING_FREQ  # 960 samples
    step_samples = OVERLAP_SEC * SAMPLING_FREQ   # 480 samples
    overlap_threshold_sec = WINDOW_SEC * 0.5     # 15 seconds
    
    windows_data = []
    
    print("Extracting and labeling 30-second windows...")
    for start_idx in range(0, len(df) - window_samples + 1, step_samples):
        end_idx = start_idx + window_samples
        window_df = df.iloc[start_idx:end_idx]
        
        window_start_time = window_df.index[0]
        window_end_time = window_df.index[-1]
        
        label = "Normal"
        max_overlap = 0
        
        # Check intersections with known events
        if not annot_df.empty:
            intersecting_events = annot_df[
                (annot_df['Start'] < window_end_time) & 
                (annot_df['End'] > window_start_time)
            ]
            
            for _, event in intersecting_events.iterrows():
                # Calculate the exact duration of overlap
                overlap_start = max(window_start_time, event['Start'])
                overlap_end = min(window_end_time, event['End'])
                overlap_duration = (overlap_end - overlap_start).total_seconds()
                
                # Rule: Overlap > 50% of the window
                if overlap_duration > overlap_threshold_sec and overlap_duration > max_overlap:
                    label = event['Label']
                    max_overlap = overlap_duration
                    
        # Store the structured window
        windows_data.append({
            'Participant': participant_name,
            'Window_Start': window_start_time,
            'Window_End': window_end_time,
            'Thorac': window_df['Thorac_Filtered'].values,
            'Flow': window_df['Flow_Filtered'].values,
            'SpO2': window_df['SpO2'].values,  # SpO2 kept raw/smoothed as it's not oscillatory breathing noise
            'Label': label
        })
        
    return windows_data

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_dataset = []
    
    # Loop through all participant folders in the Data directory
    for folder in glob.glob(os.path.join(DATA_DIR, "*/")):
        participant_windows = process_participant(folder)
        all_dataset.extend(participant_windows)
        
    if not all_dataset:
        print("No data processed. Please check the Data directory.")
        return

    # Save to Pickle
    output_path = os.path.join(OUTPUT_DIR, "processed_dataset.pkl")
    print(f"\nSaving {len(all_dataset)} windows to {output_path}...")
    
    with open(output_path, 'wb') as f:
        pickle.dump(all_dataset, f)
        
    print("Dataset creation complete!")

if __name__ == "__main__":
    main()