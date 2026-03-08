# AI for Health

This repository contains an end-to-end pipeline for processing, visualizing, and classifying physiological sensor data (SpO2, Nasal Flow, Thoracic Effort) to detect sleep irregularities such as Hypopnea and Obstructive Apnea.

## Directory Structure
Ensure your project folder is set up as follows before running the scripts:

```text
root/
│
├── Data/                           # Raw participant data
│   ├── AP20/                       # Participant folder
│   │   ├── Thorac - 30-05-2024.txt
│   │   ├── SPO2 - 30-05-2024.txt
│   │   ├── Flow - 30-05-2024.txt
│   │   ├── Flow Events - 30-05-2024.txt
│   │   └── Sleep profile - 30-05-2024.txt
│   └── AP21/                       # Next participant...
│   ........
│   ........
├── Dataset/                       
│   └── processed_dataset.pkl       # Processed data             
├── Visualizations/
│   ├── AP01_report.pdf                 
│   ├── AP02_report.pdf                 
│   ........                 
│   ........                 
├── Scripts/                       
│    ├── vis.py                      # Visualization script
│    ├── create_dataset.py           # Preprocessing & Windowing script
│    └── train_cnn.py                # 1D CNN Training & Evaluation script
├── readme.md                 
├── requirements.txt                 
└── evaluation_report.pdf                 
```
Install the required Python libraries using pip:
```bash
pip install -r requirements.txt
```
# How to Run the Pipeline
Step 1: Data Visualization
Generates a PDF report containing 5-minute batch plots of the raw sensor data, overlaid with clinical annotations and sleep stages.

```Bash
python vis.py -name "Data/AP20"
```
Output: Visualizations/AP20_report.pdf

Step 2: Dataset Creation
Filters the raw signals to isolate human breathing frequencies (0.17 - 0.4 Hz), segments the data into 30-second windows with a 50% overlap, and applies event labels based on a >50% overlap threshold.

```Bash
python create_dataset.py
```
Output: Dataset/processed_dataset.pkl

Step 3: Model Training and Evaluation
Trains a 1D Convolutional Neural Network (CNN) using Leave-One-Participant-Out Cross-Validation (LOPOCV) and handles class imbalance.

```Bash
python train_cnn.py
```
Output: evaluation_report.pdf (Contains Metrics and Confusion Matrix)

## Disclosure/Acknowledgement:
# I have used free open source AI tools while working on the project.