import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, GlobalAveragePooling1D, Dense, Dropout
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DATASET_PATH = "Dataset/processed_dataset.pkl"
BATCH_SIZE = 32
EPOCHS = 15
OUTPUT_PDF = "evaluation_report.pdf"

def load_data():
    print(f"Loading dataset from {DATASET_PATH}...")
    with open(DATASET_PATH, 'rb') as f:
        data = pickle.load(f)
    
    df = pd.DataFrame(data)
    
    X = np.stack([
        np.vstack(df['Thorac'].values),
        np.vstack(df['Flow'].values),
        np.vstack(df['SpO2'].values)
    ], axis=-1)
    
    y_raw = df['Label'].values
    participants = df['Participant'].values
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    print(f"Data Shape: {X.shape}")
    print(f"Classes found: {le.classes_}")
    return X, y, participants, le

def create_1d_cnn(input_shape, num_classes):
    model = Sequential([
        Conv1D(filters=32, kernel_size=7, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Conv1D(filters=64, kernel_size=5, activation='relu'),
        MaxPooling1D(pool_size=2),
        Conv1D(filters=128, kernel_size=3, activation='relu'),
        GlobalAveragePooling1D(), 
        Dense(64, activation='relu'),
        Dropout(0.3), 
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def standardize_data(X_train, X_test):
    X_train_scaled = np.empty_like(X_train, dtype=np.float32)
    X_test_scaled = np.empty_like(X_test, dtype=np.float32)
    
    for c in range(X_train.shape[-1]):
        mean_val = np.mean(X_train[:, :, c])
        std_val = np.std(X_train[:, :, c]) + 1e-8 
        
        X_train_scaled[:, :, c] = (X_train[:, :, c] - mean_val) / std_val
        X_test_scaled[:, :, c] = (X_test[:, :, c] - mean_val) / std_val
        
    return X_train_scaled, X_test_scaled

def main():
    X, y, participants, le = load_data()
    num_classes = len(le.classes_)
    
    logo = LeaveOneGroupOut()
    
    fold = 1
    accuracies, precisions, recalls = [], [], []
    total_conf_matrix = np.zeros((num_classes, num_classes), dtype=int)
    
    print("\nStarting Leave-One-Participant-Out Cross-Validation...")
    
    for train_index, test_index in logo.split(X, y, groups=participants):
        
        test_participant = np.unique(participants[test_index])[0]
        print(f"\n--- Fold {fold}: Testing on Participant {test_participant} ---")
        
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        X_train, X_test = standardize_data(X_train, X_test)
        
        model = create_1d_cnn(input_shape=(X_train.shape[1], X_train.shape[2]), num_classes=num_classes)
        
        # --- CLASS WEIGHTS TO FIX IMBALANCE ---
        class_weights_array = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weights_dict = dict(enumerate(class_weights_array))
        
        print(f"Training on {len(X_train)} windows, Testing on {len(X_test)} windows...")
        model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, class_weight=class_weights_dict, verbose=0)
        
        y_pred_probs = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=range(num_classes))
        
        print(f"Fold Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f}")
        
        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        total_conf_matrix += cm
        
        fold += 1

    # ==========================================
    # 5. GENERATE MULTI-PAGE PDF REPORT
    # ==========================================
    print(f"\nGenerating PDF Report: {OUTPUT_PDF}...")
    
    with PdfPages(OUTPUT_PDF) as pdf:
        
        # ------------------------------------------
        # PAGE 1: TEXT METRICS SUMMARY
        # ------------------------------------------
        fig1 = plt.figure(figsize=(8.5, 11)) # Standard US Letter size
        
        avg_acc = np.mean(accuracies)
        avg_prec = np.mean(precisions)
        avg_rec = np.mean(recalls)
        
        report_text = (
            "1D CNN Evaluation Report (LOPO Cross-Validation)\n"
            "================================================\n\n"
            f"Overall Accuracy  : {avg_acc:.4f} ± {np.std(accuracies):.4f}\n"
            f"Overall Precision : {avg_prec:.4f} ± {np.std(precisions):.4f}\n"
            f"Overall Recall    : {avg_rec:.4f} ± {np.std(recalls):.4f}\n"
        )
        
        # Center the text nicely on the page
        fig1.text(0.5, 0.5, report_text, fontsize=16, ha='center', va='center', family='monospace')
        
        # Save Page 1
        pdf.savefig(fig1)
        plt.close(fig1)

        # ------------------------------------------
        # PAGE 2: CONFUSION MATRIX HEATMAP
        # ------------------------------------------
        fig2 = plt.figure(figsize=(10, 8)) # Optimal size for a heatmap
        
        sns.heatmap(total_conf_matrix, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=le.classes_, yticklabels=le.classes_, 
                    linewidths=.5, cbar_kws={"shrink": .75})
        
        plt.title('Aggregate Confusion Matrix', fontsize=16, pad=20)
        plt.ylabel('True Label', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout() # Ensures labels don't get cut off
        
        # Save Page 2
        pdf.savefig(fig2)
        plt.close(fig2)

    print(f"Report successfully saved to {OUTPUT_PDF}")

if __name__ == "__main__":
    main()