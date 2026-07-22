"""
RailNeuron - LSTM FINAL FIX: Legacy Keras 2 + unroll=True
Combines both fixes:
1. TF_USE_LEGACY_KERAS=1 -> avoids the Keras 3 MLIR converter crash
   ("missing attribute 'value'... Failed to infer result type(s)")
2. unroll=True on both LSTM layers -> avoids needing the Flex delegate
   (FlexTensorListReserve/SetItem/Stack) that the Pi's TFLite build
   doesn't support.
Local TFLite verification is skipped (TF 2.21's Interpreter API changed
and isn't worth chasing) - we verify directly on the Raspberry Pi instead,
which is what actually matters for shipping.
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # MUST be set before tf import

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

MODEL_KERAS = "models/lstm_predictor.h5"
MODEL_OUTPUT = "models/lstm_predictor.tflite"
SCALER_OUTPUT = "models/lstm_scaler.npy"
PLOT_OUTPUT = "outputs/lstm_training_curve.png"

SEQUENCE_LENGTH = 50
PREDICTION_HORIZON = 1
EPOCHS = 30
BATCH_SIZE = 64


def find_ims_data_dir():
    candidates = [
        "datasets/4.+Bearings/4. Bearings/1st_test/1st_test",
        "datasets/4.+Bearings/4. Bearings/IMS/1st_test",
        "datasets/4.+Bearings/4. Bearings/1st_test",
        "datasets/4.+Bearings/4. Bearings/2nd_test",
        "datasets/4.+Bearings/4. Bearings/3rd_test",
        "datasets/nasa_ims/1st_test",
        "datasets/IMS/1st_test",
    ]
    for path in candidates:
        if os.path.exists(path):
            files = os.listdir(path)
            if len(files) > 10:
                print(f"[FOUND] NASA IMS data: {path} ({len(files)} files)")
                return path
    for root, dirs, files in os.walk("datasets"):
        if len(files) > 100:
            sample = files[0] if files else ""
            if sample and "." in sample and not sample.endswith(
                (".7z", ".zip", ".mat", ".png", ".jpg", ".txt", ".yaml")):
                print(f"[FOUND] Likely IMS data: {root} ({len(files)} files)")
                return root
    return None


def load_ims_data():
    valid_dir = find_ims_data_dir()
    if valid_dir is None:
        print("[ERROR] NASA IMS data not found!")
        return None
    files = sorted(os.listdir(valid_dir))
    files = [f for f in files if not f.endswith(('.txt', '.md'))]
    print(f"[INFO] Found {len(files)} timestamp files")
    files = files[:200]
    all_data = []
    for i, fname in enumerate(files):
        try:
            filepath = os.path.join(valid_dir, fname)
            data = pd.read_csv(filepath, sep="\t", header=None)
            signal = data[0].values
            all_data.append(signal)
            if i % 50 == 0:
                print(f"  Loaded {i}/{len(files)} files...")
        except Exception as e:
            print(f"[WARN] Skip {fname}: {e}")
            continue
    if not all_data:
        return None
    full_signal = np.concatenate(all_data)
    print(f"[OK] Total samples: {len(full_signal)}")
    return full_signal


def create_sequences(signal, seq_len, horizon):
    X, y = [], []
    step = 100
    for i in range(0, len(signal) - seq_len - horizon, step):
        X.append(signal[i:i + seq_len])
        y.append(signal[i + seq_len:i + seq_len + horizon])
    return np.array(X), np.array(y)


def build_lstm():
    """Legacy Keras 2 + unroll=True on both LSTM layers - this is the
    combination that should finally avoid BOTH the MLIR crash AND
    the Flex delegate requirement."""
    model = keras.Sequential([
        keras.layers.Input(shape=(SEQUENCE_LENGTH, 1)),
        keras.layers.LSTM(64, return_sequences=True, unroll=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(32, unroll=True),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(PREDICTION_HORIZON)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def main():
    print("=" * 60)
    print("RailNeuron - LSTM FINAL FIX (legacy Keras 2 + unroll=True)")
    print(f"tf_keras version: {keras.__version__}")
    print("=" * 60)

    print("\n[1/6] Loading NASA IMS data...")
    signal = load_ims_data()
    if signal is None:
        return

    print("\n[2/6] Normalizing signal...")
    scaler = MinMaxScaler()
    signal_scaled = scaler.fit_transform(signal.reshape(-1, 1)).flatten()

    print("\n[3/6] Creating sequences...")
    X, y = create_sequences(signal_scaled, SEQUENCE_LENGTH, PREDICTION_HORIZON)
    X = X.reshape(-1, SEQUENCE_LENGTH, 1)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    print("\n[4/6] Training LSTM (legacy Keras 2, unroll=True)...")
    model = build_lstm()
    model.summary()

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        verbose=1
    )

    print("\n[5/6] Saving model + scaler...")
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_KERAS)
    print(f"[SAVED] {MODEL_KERAS}")
    np.save(SCALER_OUTPUT, np.array([scaler.data_min_[0], scaler.data_max_[0]]))
    print(f"[SAVED] {SCALER_OUTPUT}")

    print("\n[6/6] Converting to TFLite (legacy Keras + unroll = no Flex needed)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]  # NOT including SELECT_TF_OPS this time - if unroll worked,
       # this line will FAIL LOUDLY if Flex is still needed, which
       # tells us immediately rather than silently shipping a broken file
    tflite_model = converter.convert()

    with open(MODEL_OUTPUT, "wb") as f:
        f.write(tflite_model)
    print(f"[SAVED] {MODEL_OUTPUT} ({len(tflite_model)/1024:.1f} KB)")
    print("[OK] No Flex-ops warning appeared above = model is Pi-compatible!")
    print("     (If you see a 'Flex ops' warning above this line, unroll")
    print("      did not fully take effect - flag this back immediately.)")

    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('LSTM Training Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Train MAE')
    plt.plot(history.history['val_mae'], label='Val MAE')
    plt.title('Mean Absolute Error')
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_OUTPUT, dpi=120)
    print(f"[SAVED] {PLOT_OUTPUT}")

    print(f"\n*** Final Val Loss: {history.history['val_loss'][-1]:.6f} ***")
    print("=" * 60)
    print("DONE! Skipping local verification (TF 2.21 API changed).")
    print("Next: scp models/lstm_predictor.tflite + lstm_scaler.npy to RPi,")
    print("      then check the Pi's own logs to confirm it loads clean.")
    print("=" * 60)


if __name__ == "__main__":
    main()