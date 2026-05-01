"""
RailNeuron - LSTM Time-Series Predictor [MULTIVARIATE + ROBUST EXPORT]
Trains on ALL channels of NASA IMS bearing data simultaneously.
Saves Keras model FIRST, then attempts multiple TFLite conversion paths.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Reshape
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

MODEL_KERAS = "models/lstm_predictor.keras"
MODEL_OUTPUT = "models/lstm_predictor.tflite"
SCALER_OUTPUT = "models/lstm_scaler.npy"
PLOT_OUTPUT = "outputs/lstm_training_curve.png"
SAVED_MODEL_DIR = "models/lstm_saved_model"

SEQUENCE_LENGTH = 50
PREDICTION_HORIZON = 1
EPOCHS = 30
BATCH_SIZE = 64


def find_ims_data_dir():
    candidates = [
        "datasets/4.+Bearings/4. Bearings/IMS/1st_test",
        "datasets/4.+Bearings/4. Bearings/IMS/2nd_test",
        "datasets/4.+Bearings/4. Bearings/IMS/3rd_test",
        "datasets/4.+Bearings/4. Bearings/1st_test",
        "datasets/4.+Bearings/4. Bearings/2nd_test",
        "datasets/4.+Bearings/4. Bearings/3rd_test",
        "datasets/nasa_ims/1st_test",
        "datasets/nasa_ims/2nd_test",
        "datasets/IMS/1st_test",
        "datasets/IMS/2nd_test",
    ]

    for path in candidates:
        if os.path.exists(path):
            files = [f for f in os.listdir(path)
                     if os.path.isfile(os.path.join(path, f))]
            if len(files) > 10:
                print(f"[FOUND] NASA IMS data: {path} ({len(files)} files)")
                return path

    print("[INFO] Searching all subdirectories...")
    for root, dirs, files in os.walk("datasets"):
        if len(files) > 100:
            sample = files[0] if files else ""
            if sample and "." in sample and not sample.endswith(
                (".7z", ".zip", ".mat", ".png", ".jpg", ".txt", ".yaml", ".pdf", ".rar")
            ):
                print(f"[FOUND] Likely IMS data: {root} ({len(files)} files)")
                return root
    return None


def load_ims_data():
    valid_dir = find_ims_data_dir()
    if valid_dir is None:
        print("[ERROR] NASA IMS data not found!")
        return None

    # Files only - skip subdirectories like the nested 1st_test/
    all_entries = sorted(os.listdir(valid_dir))
    files = [f for f in all_entries
             if os.path.isfile(os.path.join(valid_dir, f))
             and not f.endswith(('.txt', '.md', '.pdf'))]
    print(f"[INFO] Found {len(files)} timestamp files")

    files = files[:200]

    all_data = []
    expected_cols = None
    for i, fname in enumerate(files):
        try:
            filepath = os.path.join(valid_dir, fname)
            data = pd.read_csv(filepath, sep="\t", header=None)
            signal = data.values
            if expected_cols is None:
                expected_cols = signal.shape[1]
                print(f"[INFO] Detected {expected_cols} channels per file")
            elif signal.shape[1] != expected_cols:
                print(f"[WARN] Skip {fname}: column mismatch ({signal.shape[1]} vs {expected_cols})")
                continue
            all_data.append(signal)
            if i % 50 == 0:
                print(f"  Loaded {i}/{len(files)} files...")
        except Exception as e:
            print(f"[WARN] Skip {fname}: {e}")
            continue

    if not all_data:
        print("[ERROR] No data loaded!")
        return None

    full_signal = np.vstack(all_data)
    print(f"[OK] Total samples: {full_signal.shape[0]}, channels: {full_signal.shape[1]}")
    return full_signal


def create_sequences(signal, seq_len, horizon):
    X, y = [], []
    step = 100
    n_samples, n_channels = signal.shape
    for i in range(0, n_samples - seq_len - horizon, step):
        X.append(signal[i:i + seq_len, :])
        y.append(signal[i + seq_len:i + seq_len + horizon, :])
    return np.array(X), np.array(y)


def build_lstm(num_channels):
    model = Sequential([
        Input(shape=(SEQUENCE_LENGTH, num_channels)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(PREDICTION_HORIZON * num_channels),
        Reshape((PREDICTION_HORIZON, num_channels))
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def convert_to_tflite(model, num_channels):
    """Try multiple TFLite conversion paths, return True on success."""

    # Path 1: Direct from Keras model
    print("\n  [Path 1] Direct keras -> tflite...")
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        converter._experimental_lower_tensor_list_ops = False
        tflite_model = converter.convert()
        with open(MODEL_OUTPUT, "wb") as f:
            f.write(tflite_model)
        print(f"  [SAVED] {MODEL_OUTPUT} ({len(tflite_model) / 1024:.1f} KB)")
        return True
    except Exception as e:
        print(f"  [FAIL] Path 1: {type(e).__name__}: {str(e)[:120]}")

    # Path 2: SavedModel intermediate
    print("\n  [Path 2] keras -> SavedModel -> tflite...")
    try:
        @tf.function(input_signature=[
            tf.TensorSpec(shape=[1, SEQUENCE_LENGTH, num_channels], dtype=tf.float32)
        ])
        def serving_fn(x):
            return model(x)

        tf.saved_model.save(
            model,
            SAVED_MODEL_DIR,
            signatures={'serving_default': serving_fn.get_concrete_function()}
        )
        print(f"  [SAVED] {SAVED_MODEL_DIR}")

        converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        converter._experimental_lower_tensor_list_ops = False
        tflite_model = converter.convert()

        with open(MODEL_OUTPUT, "wb") as f:
            f.write(tflite_model)
        print(f"  [SAVED] {MODEL_OUTPUT} ({len(tflite_model) / 1024:.1f} KB)")
        return True
    except Exception as e:
        print(f"  [FAIL] Path 2: {type(e).__name__}: {str(e)[:120]}")

    # Path 3: Concrete function
    print("\n  [Path 3] concrete function -> tflite...")
    try:
        @tf.function(input_signature=[
            tf.TensorSpec(shape=[1, SEQUENCE_LENGTH, num_channels], dtype=tf.float32)
        ])
        def model_fn(x):
            return model(x)

        concrete_func = model_fn.get_concrete_function()
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        converter._experimental_lower_tensor_list_ops = False
        tflite_model = converter.convert()

        with open(MODEL_OUTPUT, "wb") as f:
            f.write(tflite_model)
        print(f"  [SAVED] {MODEL_OUTPUT} ({len(tflite_model) / 1024:.1f} KB)")
        return True
    except Exception as e:
        print(f"  [FAIL] Path 3: {type(e).__name__}: {str(e)[:120]}")

    return False


def main():
    print("=" * 60)
    print("RailNeuron - LSTM Time-Series Predictor (Multivariate)")
    print("=" * 60)

    print("\n[1/6] Loading NASA IMS data...")
    signal = load_ims_data()
    if signal is None:
        return

    print("\n[2/6] Normalizing signal (per-channel)...")
    scaler = MinMaxScaler()
    signal_scaled = scaler.fit_transform(signal)
    print(f"  Per-channel min: {scaler.data_min_}")
    print(f"  Per-channel max: {scaler.data_max_}")

    print("\n[3/6] Creating sequences...")
    X, y = create_sequences(signal_scaled, SEQUENCE_LENGTH, PREDICTION_HORIZON)
    num_channels = X.shape[2]
    print(f"  X shape: {X.shape}, y shape: {y.shape}")

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    print("\n[4/6] Training LSTM...")
    model = build_lstm(num_channels)
    model.summary()

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        verbose=1
    )

    # CRITICAL: save Keras model BEFORE conversion attempts
    print("\n[5/6] Saving Keras model + scaler...")
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_KERAS)
    print(f"[SAVED] {MODEL_KERAS}")
    np.save(SCALER_OUTPUT, np.array([scaler.data_min_, scaler.data_max_]))
    print(f"[SAVED] {SCALER_OUTPUT} (shape: 2 x {num_channels})")

    print("\n[6/6] Converting to TFLite (trying multiple paths)...")
    success = convert_to_tflite(model, num_channels)

    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('LSTM Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Train MAE')
    plt.plot(history.history['val_mae'], label='Val MAE')
    plt.title('Mean Absolute Error')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()

    plt.tight_layout()
    plt.savefig(PLOT_OUTPUT, dpi=120)
    print(f"\n[SAVED] {PLOT_OUTPUT}")

    print(f"\n*** Final Val Loss: {history.history['val_loss'][-1]:.6f} ***")
    print(f"*** Final Val MAE:  {history.history['val_mae'][-1]:.6f} ***")
    print("=" * 60)
    if success:
        print("DONE! LSTM trained AND converted to TFLite.")
    else:
        print("LSTM trained successfully but TFLite conversion failed.")
        print(f"Keras model saved at: {MODEL_KERAS}")
        print("Run convert_lstm_legacy.py to convert under legacy Keras.")
    print("=" * 60)


if __name__ == "__main__":
    main()