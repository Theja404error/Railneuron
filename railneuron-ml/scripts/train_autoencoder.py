import numpy as np
import pandas as pd
from scipy.io import loadmat
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import os, warnings
warnings.filterwarnings('ignore')

DATASET_PATH = r"C:\railneuron-ml\datasets\cwru"
MODEL_OUT    = r"C:\railneuron-ml\models"
WINDOW_SIZE  = 512
STEP_SIZE    = 256
EPOCHS       = 50
BATCH_SIZE   = 64

FILE_LABELS = {
    "Time_Normal_1_098": 0,
    "IR007_1_110":       1,
    "IR014_1_175":       1,
    "OR007_6_1_136":     1,
    "OR014_6_1_202":     1,
    "B007_1_123":        1,
    "B014_1_190":        1,
}

def load_signal(fname):
    mat  = loadmat(os.path.join(DATASET_PATH, fname + ".mat"))
    keys = [k for k in mat.keys() if not k.startswith('_')]
    de   = [k for k in keys if 'DE' in k.upper()]
    key  = de[0] if de else keys[0]
    return mat[key].flatten().astype(np.float32)

def extract_features(signal):
    features = []
    for i in range(0, len(signal) - WINDOW_SIZE, STEP_SIZE):
        w = signal[i:i + WINDOW_SIZE]
        rms      = np.sqrt(np.mean(w**2))
        peak     = np.max(np.abs(w))
        kurtosis = np.mean((w - np.mean(w))**4) / (np.std(w)**4 + 1e-8)
        crest    = peak / (rms + 1e-8)
        std      = np.std(w)
        mean_abs = np.mean(np.abs(w))
        skew     = np.mean((w - np.mean(w))**3) / (std**3 + 1e-8)
        features.append([rms, peak, kurtosis, crest, std, mean_abs, skew])
    return np.array(features, dtype=np.float32)

def build_autoencoder(input_dim):
    inp = layers.Input(shape=(input_dim,))

    # Encoder
    x = layers.Dense(32, activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(16, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    encoded = layers.Dense(8, activation='relu')(x)

    # Decoder
    x = layers.Dense(16, activation='relu')(encoded)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    decoded = layers.Dense(input_dim, activation='linear')(x)

    autoencoder = models.Model(inp, decoded)
    encoder     = models.Model(inp, encoded)
    return autoencoder, encoder

def main():
    print("="*55)
    print("  RailNeuron — Autoencoder Anomaly Detector Training")
    print("="*55)

    print("\n[1] Extracting features from CWRU signals...")
    normal_features = []
    fault_features  = []

    for fname, label in FILE_LABELS.items():
        fpath = os.path.join(DATASET_PATH, fname + ".mat")
        if not os.path.exists(fpath):
            print(f"  Skipping {fname}")
            continue
        signal   = load_signal(fname)
        features = extract_features(signal)
        if label == 0:
            normal_features.append(features)
            print(f"  NORMAL  {fname:30s} → {len(features)} windows")
        else:
            fault_features.append(features)
            print(f"  FAULT   {fname:30s} → {len(features)} windows")

    normal_data = np.concatenate(normal_features, axis=0)
    fault_data  = np.concatenate(fault_features,  axis=0)

    print(f"\n  Normal samples : {len(normal_data)}")
    print(f"  Fault  samples : {len(fault_data)}")

    # Scale features
    scaler = MinMaxScaler()
    normal_scaled = scaler.fit_transform(normal_data)
    fault_scaled  = scaler.transform(fault_data)

    # Save scaler params
    np.save(os.path.join(MODEL_OUT, 'ae_scaler_min.npy'),   scaler.data_min_)
    np.save(os.path.join(MODEL_OUT, 'ae_scaler_scale.npy'), scaler.scale_)

    # Train only on NORMAL data
    X_train, X_val = train_test_split(
        normal_scaled, test_size=0.2, random_state=42
    )
    print(f"\n[2] Training autoencoder on normal data only...")
    print(f"  Train: {len(X_train)}  Val: {len(X_val)}")

    autoencoder, encoder = build_autoencoder(normal_scaled.shape[1])
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.5, patience=4, verbose=1
        )
    ]

    history = autoencoder.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # Find threshold
    print("\n[3] Computing anomaly threshold...")
    normal_recon  = autoencoder.predict(normal_scaled, verbose=0)
    normal_errors = np.mean((normal_scaled - normal_recon)**2, axis=1)

    fault_recon   = autoencoder.predict(fault_scaled,  verbose=0)
    fault_errors  = np.mean((fault_scaled  - fault_recon)**2,  axis=1)

    threshold = np.percentile(normal_errors, 95)
    np.save(os.path.join(MODEL_OUT, 'ae_threshold.npy'), threshold)

    normal_detected = np.sum(normal_errors > threshold)
    fault_detected  = np.sum(fault_errors  > threshold)
    total_normal    = len(normal_errors)
    total_fault     = len(fault_errors)

    print(f"  Threshold (95th pct) : {threshold:.6f}")
    print(f"  Normal false alarm   : {normal_detected}/{total_normal} "
          f"({normal_detected/total_normal*100:.1f}%)")
    print(f"  Fault detection rate : {fault_detected}/{total_fault}  "
          f"({fault_detected/total_fault*100:.1f}%)")

    # Export TFLite
    print("\n[4] Exporting to TFLite...")
    converter    = tf.lite.TFLiteConverter.from_keras_model(autoencoder)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    out_path     = os.path.join(MODEL_OUT, 'autoencoder.tflite')
    with open(out_path, 'wb') as f:
        f.write(tflite_model)
    size = os.path.getsize(out_path) / 1024
    print(f"  TFLite model → {out_path}")
    print(f"  Model size   : {size:.1f} KB")

    # Save Keras model
    autoencoder.save(os.path.join(MODEL_OUT, 'autoencoder.keras'))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history['loss'],     label='Train')
    axes[0].plot(history.history['val_loss'], label='Val')
    axes[0].set_title('Autoencoder Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    axes[1].hist(normal_errors, bins=50, alpha=0.6,
                 label='Normal',    color='green')
    axes[1].hist(fault_errors,  bins=50, alpha=0.6,
                 label='Fault',     color='red')
    axes[1].axvline(threshold, color='black',
                    linestyle='--', label=f'Threshold={threshold:.4f}')
    axes[1].set_title('Reconstruction Error Distribution')
    axes[1].set_xlabel('MSE')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_OUT, 'autoencoder_results.png'), dpi=150)
    print(f"\n[5] Plot saved → {MODEL_OUT}\\autoencoder_results.png")
    plt.show()

    print("\n" + "="*55)
    print("  Autoencoder training complete!")
    print(f"  TFLite → {MODEL_OUT}\\autoencoder.tflite")
    print("  Copy to RPi: ~/railneuron/models/")
    print("="*55)

if __name__ == "__main__":
    main()