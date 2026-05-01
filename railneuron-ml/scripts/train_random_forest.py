"""
RailNeuron - Random Forest Sensor Fusion Classifier
Trains on CWRU dataset with extracted statistical features
Output: random_forest.pkl (for sklearn) + features info
Training time: ~5 minutes
"""

import os
import numpy as np
import scipy.io
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ============== CONFIG ==============
DATASET_PATH = "datasets/cwru"
MODEL_OUTPUT = "models/random_forest.pkl"
FEATURES_OUTPUT = "models/rf_features.npy"
PLOT_OUTPUT = "outputs/rf_confusion_matrix.png"

WINDOW_SIZE = 1024
STEP_SIZE = 512

# Class mapping (folder/file pattern → label)
CLASS_MAP = {
    "Time_Normal": 0,
    "B007": 1,    # Ball fault
    "B014": 1,
    "B021": 1,
    "IR007": 2,   # Inner race
    "IR014": 2,
    "IR021": 2,
    "OR007": 3,   # Outer race
    "OR014": 3,
    "OR021": 3,
}
CLASS_NAMES = ["Normal", "Ball Fault", "Inner Race", "Outer Race"]

# ============== FEATURE EXTRACTION ==============
def extract_features(window):
    """Extract 12 statistical/frequency features from a vibration window."""
    features = [
        np.mean(window),
        np.std(window),
        np.max(window),
        np.min(window),
        np.median(window),
        np.percentile(window, 25),
        np.percentile(window, 75),
        np.sqrt(np.mean(window**2)),  # RMS
        np.mean(np.abs(window)),
        np.max(np.abs(window)) / (np.sqrt(np.mean(window**2)) + 1e-9),  # Crest factor
        np.mean(window**4) / (np.mean(window**2)**2 + 1e-9),  # Kurtosis
        np.mean(window**3) / (np.std(window)**3 + 1e-9),  # Skewness
    ]
    return features

FEATURE_NAMES = ["mean", "std", "max", "min", "median", "q25", "q75", 
                 "rms", "mean_abs", "crest", "kurtosis", "skewness"]

# ============== LOAD DATA ==============
def load_cwru_data():
    """Load all CWRU .mat files, extract windows, label them."""
    X, y = [], []
    
    for filename in os.listdir(DATASET_PATH):
        if not filename.endswith(".mat"):
            continue
        
        # Determine class from filename
        label = None
        for prefix, lbl in CLASS_MAP.items():
            if filename.startswith(prefix):
                label = lbl
                break
        
        if label is None:
            print(f"[SKIP] Unknown file: {filename}")
            continue
        
        filepath = os.path.join(DATASET_PATH, filename)
        mat = scipy.io.loadmat(filepath)
        
        # Find DE (Drive End) signal — varies by file
        signal = None
        for key in mat.keys():
            if "DE_time" in key:
                signal = mat[key].flatten()
                break
        
        if signal is None:
            print(f"[SKIP] No DE_time in {filename}")
            continue
        
        # Window the signal and extract features
        for i in range(0, len(signal) - WINDOW_SIZE, STEP_SIZE):
            window = signal[i:i + WINDOW_SIZE]
            features = extract_features(window)
            X.append(features)
            y.append(label)
        
        print(f"[OK] {filename} → label {label} ({CLASS_NAMES[label]})")
    
    return np.array(X), np.array(y)

# ============== TRAIN ==============
def main():
    print("=" * 60)
    print("RailNeuron - Random Forest Sensor Fusion Training")
    print("=" * 60)
    
    print("\n[1/4] Loading CWRU dataset and extracting features...")
    X, y = load_cwru_data()
    print(f"\nTotal samples: {len(X)}")
    print(f"Feature dimensions: {X.shape[1]}")
    print(f"Class distribution: {np.bincount(y)}")
    
    print("\n[2/4] Splitting train/test (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    print("\n[3/4] Training Random Forest (100 trees, max_depth=20)...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    model.fit(X_train, y_train)
    
    print("\n[4/4] Evaluating...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n*** Test Accuracy: {accuracy * 100:.2f}% ***\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
    
    # Feature importance
    print("\nTop Feature Importance:")
    importances = sorted(zip(FEATURE_NAMES, model.feature_importances_), 
                         key=lambda x: -x[1])
    for name, imp in importances[:5]:
        print(f"  {name}: {imp:.4f}")
    
    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_OUTPUT)
    np.save(FEATURES_OUTPUT, np.array(FEATURE_NAMES))
    print(f"\n[SAVED] {MODEL_OUTPUT}")
    print(f"[SAVED] {FEATURES_OUTPUT}")
    
    # Confusion matrix plot
    os.makedirs("outputs", exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f'Random Forest Confusion Matrix (Acc: {accuracy*100:.2f}%)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(PLOT_OUTPUT, dpi=120)
    print(f"[SAVED] {PLOT_OUTPUT}")
    
    print("\n" + "=" * 60)
    print("DONE! Random Forest trained successfully.")
    print("=" * 60)

if __name__ == "__main__":
    main()
