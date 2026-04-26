import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
import warnings
warnings.filterwarnings('ignore')

# ─── CONFIG ───────────────────────────────────────────
DATASET_PATH  = r"C:\railneuron-ml\datasets\cwru"
MODEL_OUT     = r"C:\railneuron-ml\models"
WINDOW_SIZE   = 512
STEP_SIZE     = 256
BATCH_SIZE    = 32
EPOCHS        = 30
# ──────────────────────────────────────────────────────

# Map filenames to class labels
FILE_LABELS = {
    "Time_Normal_1_098": "NORMAL",
    "IR007_1_110":       "INNER_RACE",
    "IR014_1_175":       "INNER_RACE",
    "IR021_1_214":       "INNER_RACE",
    "OR007_6_1_136":     "OUTER_RACE",
    "OR014_6_1_202":     "OUTER_RACE",
    "OR021_6_1_239":     "OUTER_RACE",
    "B007_1_123":        "BALL_FAULT",
    "B014_1_190":        "BALL_FAULT",
    "B021_1_227":        "BALL_FAULT",
}

def load_mat_signal(filepath):
    mat  = loadmat(filepath)
    keys = [k for k in mat.keys() if not k.startswith('_')]
    # Find the drive end accelerometer key
    de_keys = [k for k in keys if 'DE' in k.upper()]
    key     = de_keys[0] if de_keys else keys[0]
    signal  = mat[key].flatten().astype(np.float32)
    return signal

def normalize(signal):
    mean = np.mean(signal)
    std  = np.std(signal) + 1e-8
    return (signal - mean) / std

def create_windows(signal, label, window=512, step=256):
    X, y = [], []
    for start in range(0, len(signal) - window, step):
        seg = signal[start:start + window]
        X.append(seg)
        y.append(label)
    return np.array(X), np.array(y)

def load_all_data():
    print("\n[1] Loading CWRU dataset...")
    all_X, all_y = [], []

    for fname, label in FILE_LABELS.items():
        fpath = os.path.join(DATASET_PATH, fname + ".mat")
        if not os.path.exists(fpath):
            print(f"  Skipping {fname} — file not found")
            continue
        signal = load_mat_signal(fpath)
        signal = normalize(signal)
        X, y   = create_windows(signal, label, WINDOW_SIZE, STEP_SIZE)
        all_X.append(X)
        all_y.append(y)
        print(f"  Loaded {fname:30s} → {len(X)} windows → {label}")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    print(f"\n  Total windows: {len(X)}")
    print(f"  Classes: {np.unique(y)}")
    return X, y

def build_1dcnn(input_shape, num_classes):
    model = models.Sequential([
        # Block 1
        layers.Conv1D(32, kernel_size=7, activation='relu',
                      input_shape=input_shape, padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),

        # Block 2
        layers.Conv1D(64, kernel_size=5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),

        # Block 3
        layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        # Classifier
        layers.GlobalAveragePooling1D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def plot_results(history, cm, classes):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'],     label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Val')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    # Loss
    axes[1].plot(history.history['loss'],     label='Train')
    axes[1].plot(history.history['val_loss'], label='Val')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()

    # Confusion matrix
    im = axes[2].imshow(cm, cmap='Blues')
    axes[2].set_xticks(range(len(classes)))
    axes[2].set_yticks(range(len(classes)))
    axes[2].set_xticklabels(classes, rotation=45, ha='right')
    axes[2].set_yticklabels(classes)
    axes[2].set_title('Confusion Matrix')
    for i in range(len(classes)):
        for j in range(len(classes)):
            axes[2].text(j, i, cm[i, j],
                        ha='center', va='center', color='black')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_OUT, 'training_results.png'), dpi=150)
    print(f"\n[5] Plot saved → {MODEL_OUT}\\training_results.png")
    plt.show()

def export_tflite(model):
    print("\n[4] Exporting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    out_path = os.path.join(MODEL_OUT, 'vibration_cnn.tflite')
    with open(out_path, 'wb') as f:
        f.write(tflite_model)
    size = os.path.getsize(out_path) / 1024
    print(f"  TFLite model saved → {out_path}")
    print(f"  Model size: {size:.1f} KB")
    return out_path

def main():
    print("="*55)
    print("  RailNeuron — 1D-CNN Vibration Classifier Training")
    print("="*55)

    # Load data
    X, y_raw = load_all_data()

    # Encode labels
    le      = LabelEncoder()
    y       = le.fit_transform(y_raw)
    classes = le.classes_
    print(f"\n  Label mapping:")
    for i, c in enumerate(classes):
        print(f"    {i} → {c}")

    # Save label mapping
    np.save(os.path.join(MODEL_OUT, 'cnn_classes.npy'), classes)

    # Reshape for CNN
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[2] Train: {len(X_train)}  Test: {len(X_test)}")

    # Build model
    model = build_1dcnn((WINDOW_SIZE, 1), len(classes))
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.5, patience=3, verbose=1
        )
    ]

    # Train
    print(f"\n[3] Training for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  Test Accuracy : {acc*100:.2f}%")
    print(f"  Test Loss     : {loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))

    cm = confusion_matrix(y_test, y_pred)

    # Export TFLite
    export_tflite(model)

    # Save Keras model too
    keras_path = os.path.join(MODEL_OUT, 'vibration_cnn.keras')
    model.save(keras_path)
    print(f"  Keras model saved → {keras_path}")

    # Plot
    plot_results(history, cm, classes)

    print("\n" + "="*55)
    print("  Training complete!")
    print(f"  TFLite model → {MODEL_OUT}\\vibration_cnn.tflite")
    print("  Copy this file to RPi: ~/railneuron/models/")
    print("="*55)

if __name__ == "__main__":
    main()