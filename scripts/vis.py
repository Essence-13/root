import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import argparse
import os
import glob
import sys

# ==========================================
# 1. CONFIGURATION
# ==========================================
SAMPLING_FREQ = 32  # Hz
BATCH_DURATION_MIN = 5  # Minutes per plot
X_AXIS_TICK_SEC = 5     # Seconds between x-axis ticks
OUTPUT_DIR = "Visualizations"
LINES_TO_SKIP = 7      # Number of header lines to ignore in each file


# ==========================================
# Helper to dynamically find files
# ==========================================
def find_file(directory, patterns):
    # If a single string is passed, convert it to a list
    if isinstance(patterns, str):
        patterns = [patterns]
        
    for pattern in patterns:
        search_path = os.path.join(directory, pattern)
        files = glob.glob(search_path)
        if files:
            return files[0]  # Return the first one we find
            
    print(f"Error: Could not find any file matching {patterns} in '{directory}'")
    sys.exit(1)

# ==========================================
# 2. LOAD DATA
# ==========================================
def get_data(data_dir):
    thorac_file = find_file(data_dir, "Thorac*.txt")
    spo2_file = find_file(data_dir, "SPO2*.txt")
    possible_flow_names = ["Flow  -*.txt","Flow -*.txt", "Flow Signal*.txt", "Flow Nasal*.txt"]
    flow_file = find_file(data_dir, possible_flow_names)
    # flow_file = find_file(data_dir, "Flow -*.txt") # Note the hyphen to avoid 'Flow Events'

    # Added skiprows=LINES_TO_SKIP to ignore the metadata header
    df_thorac = pd.read_csv(thorac_file, sep=';', on_bad_lines="warn", skiprows=LINES_TO_SKIP)
    df_thorac.columns = ['DateTime','Thorac']
    df_thorac['DateTime'] = pd.to_datetime(df_thorac['DateTime'], format='%d.%m.%Y %H:%M:%S,%f', errors='coerce')
    df_thorac = df_thorac.sort_values(by='DateTime')
    print(f"Thorac Data Collected. Length: {len(df_thorac)}")

    df_spo2 = pd.read_csv(spo2_file, sep=';', on_bad_lines="warn", skiprows=LINES_TO_SKIP)
    df_spo2.columns = ['DateTime','SpO2']
    df_spo2['DateTime'] = pd.to_datetime(df_spo2['DateTime'], format='%d.%m.%Y %H:%M:%S,%f', errors='coerce')
    df_spo2 = df_spo2.sort_values(by='DateTime')
    print(f"Spo2 Data Collected. Length: {len(df_spo2)}")

    df_flow = pd.read_csv(flow_file, sep=';', on_bad_lines="warn", skiprows=LINES_TO_SKIP)
    df_flow.columns = ['DateTime','Flow']
    df_flow['DateTime'] = pd.to_datetime(df_flow['DateTime'], format='%d.%m.%Y %H:%M:%S,%f', errors='coerce')
    df_flow = df_flow.sort_values(by='DateTime')
    print(f"Flow Data Collected. Length: {len(df_flow)}")

    df = pd.merge(df_thorac, df_spo2, on='DateTime', how='outer')
    df = pd.merge(df, df_flow, on='DateTime', how='outer')
    
    # Sort chronologically after outer merge
    df = df.sort_values(by='DateTime')
    print(f"Dataframes Merged. Total rows: {len(df)}")
    return df

def load_annotations(filepath):
    print(f"Loading annotations from {filepath}...")
    parsed_data = []
    
    with open(filepath, 'r') as file:
        # Skip the first N header lines
        for _ in range(5):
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
                        
                    parsed_data.append({
                        'Start': start_dt, 
                        'End': end_dt, 
                        'Label': label
                    })
                except Exception as e:
                    print(f"Warning: Could not parse annotation line: '{line}'. Error: {e}")
                
    annot_df = pd.DataFrame(parsed_data)
    print(f"Loaded {len(annot_df)} annotations.")
    return annot_df

def load_stage_annotations(filepath):
    print(f"Loading sleep stages from {filepath}...")
    parsed_data = []
    
    with open(filepath, 'r') as file:
        # Skip the first N header lines
        for _ in range(LINES_TO_SKIP):
            next(file, None)
            
        for line in file:
            line = line.strip()
            if not line: continue
            
            parts = line.split(';')
            if len(parts) >= 2:
                time_str = parts[0].strip()
                label = parts[1].strip()
                
                try:
                    start_dt = pd.to_datetime(time_str, format='%d.%m.%Y %H:%M:%S,%f')
                    end_dt = start_dt + pd.Timedelta(seconds=30)
                    
                    parsed_data.append({
                        'Start': start_dt, 
                        'End': end_dt, 
                        'Label': label
                    })
                except Exception as e:
                    print(f"Warning: Could not parse sleep stage line: '{line}'. Error: {e}")
                
    stage_df = pd.DataFrame(parsed_data)
    print(f"Loaded {len(stage_df)} sleep stage epochs.")
    return stage_df

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Generate PDF from Participant Sensor Data.")
    parser.add_argument('-name', required=True, help='Path to the participant folder (e.g., Data/AP20)')
    args = parser.parse_args()

    data_dir = args.name
    participant_name = os.path.basename(os.path.normpath(data_dir))
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_pdf_path = os.path.join(OUTPUT_DIR, f"{participant_name}_report.pdf")

    df = get_data(data_dir)
    print("DataFrame Loaded.")
    df.set_index('DateTime', inplace=True)
    
    print("Loading Annotations...")
    events_file = find_file(data_dir, "Flow Events*.txt")
    annot_df = load_annotations(events_file)
    
    sleep_profile_file = find_file(data_dir, "Sleep profile*.txt")
    stage_annot_df = load_stage_annotations(sleep_profile_file)

    start_time = df.index[0]
    end_time = df.index[-1]
    current_start = start_time
    batch_num = 1

    print(f"\nGenerating PDF: {output_pdf_path}...")

    with PdfPages(output_pdf_path) as pdf:
        while current_start < end_time:
            current_end = current_start + pd.Timedelta(minutes=BATCH_DURATION_MIN)
            
            batch_df = df[(df.index >= current_start) & (df.index < current_end)]
            
            if batch_df.empty:
                break
                
            fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
            
            spo2_clean = batch_df['SpO2'].dropna()
            
            # Sensor 1: SpO2
            axes[0].plot(spo2_clean.index, spo2_clean, color='blue', linewidth=1)
            axes[0].set_ylabel('SpO2 (%)')
            axes[0].grid(True, linestyle='--', alpha=0.5)

            # Sensor 2: Nasal Flow
            axes[1].plot(batch_df.index, batch_df['Flow'], color='green', linewidth=1)
            axes[1].set_ylabel('Nasal Flow (L/min)')
            axes[1].grid(True, linestyle='--', alpha=0.5)

            # Sensor 3: Thorac
            axes[2].plot(batch_df.index, batch_df['Thorac'], color='red', linewidth=1)
            axes[2].set_ylabel('Thorac')
            axes[2].grid(True, linestyle='--', alpha=0.5)

            # --- ANNOTATIONS ---
            batch_annots = annot_df[
                (annot_df['Start'] < current_end) & 
                (annot_df['End'] > current_start)
            ]
            
            for _, row in batch_annots.iterrows():
                for ax in axes:
                    ax.axvspan(row['Start'], row['End'], color='orange', alpha=0.3)
                
                text_x_position = max(row['Start'], current_start)
                axes[0].text(text_x_position, axes[0].get_ylim()[1], row['Label'], 
                             rotation=45, color='darkorange', fontweight='bold', ha='left')

            # --- SLEEP STAGE ANNOTATIONS ---
            batch_stages = stage_annot_df[
                (stage_annot_df['Start'] < current_end) & 
                (stage_annot_df['End'] > current_start)
            ]
            
            for _, row in batch_stages.iterrows():
                for ax in axes:
                    ax.axvline(row['Start'], color='gray', linestyle=':', linewidth=1.5, alpha=0.6)
                
                text_x_position = max(row['Start'], current_start) + pd.Timedelta(seconds=1)
                axes[0].text(text_x_position, axes[0].get_ylim()[1], row['Label'], 
                             color='purple', fontsize=10, fontweight='bold', va='top')

            # --- X-AXIS FORMATTING ---
            axes[2].xaxis.set_major_locator(mdates.SecondLocator(interval=X_AXIS_TICK_SEC))
            axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%d %H:%M:%S'))
            plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=90, fontsize=8)

            # Title
            title_str = f"Batch {batch_num}: {current_start.strftime('%Y-%m-%d %H:%M:%S')} to {current_end.strftime('%H:%M:%S')}"
            fig.suptitle(title_str, fontsize=16)

            # SAVE
            pdf.savefig(fig)
            plt.close(fig) 
            
            # print(f"Batch {batch_num} processed.")

            current_start += pd.Timedelta(minutes=BATCH_DURATION_MIN)
            batch_num += 1

    print(f"\nSuccess! PDF saved to {output_pdf_path}")

if __name__ == "__main__":
    main()