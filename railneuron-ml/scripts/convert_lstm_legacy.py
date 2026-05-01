"""
RailNeuron - LSTM TFLite Converter (Legacy Keras 2 fallback)
Run this AFTER train_lstm.py if the in-script conversion failed.

Usage:
  Windows PowerShell:
    $env:TF_USE_LEGACY_KERAS="1"; python scripts\convert_lstm_legacy.py

  Windows CMD:
    set TF_USE_LEGACY_KERAS=1 && python scripts\convert_lstm_legacy.py

Requires: pip install tf-keras
"""
import os

# CRITICAL: must be set BEFORE importing tensorflow
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import numpy as np

MODEL_KERAS = "models/lstm_predictor.keras"
MODEL_OUTPUT = "models/lstm_predictor.tflite"
SAVED_MODEL_DIR = "models/lstm_saved_model"

SEQUENCE_LENGTH = 50


def main():
    print("=" * 60)
    print("RailNeuron - LSTM TFLite Converter (Legacy Keras)")
    print("=" * 60)
    print(f"TF version: {tf.__version__}")
    print(f"TF_USE_LEGACY_KERAS: {os.environ.get('TF_USE_LEGACY_KERAS')}")

    if not os.path.exists(MODEL_KERAS):
        print(f"[ERROR] {MODEL_KERAS} not found. Run train_lstm.py first.")
        return

    print(f"\n[1/3] Loading {MODEL_KERAS}...")
    model = tf.keras.models.load_model(MODEL_KERAS)
    model.summary()

    # Get input shape from the loaded model
    input_shape = model.input_shape
    num_channels = input_shape[-1]
    seq_len = input_shape[-2]
    print(f"  Detected input shape: {input_shape}")
    print(f"  seq_len={seq_len}, num_channels={num_channels}")

    # Try direct conversion first (works in Keras 2)
    print("\n[2/3] Attempting direct TFLite conversion...")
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
        print(f"[SAVED] {MODEL_OUTPUT} ({len(tflite_model) / 1024:.1f} KB)")
        print("\nDONE.")
        return
    except Exception as e:
        print(f"[FAIL] Direct path: {type(e).__name__}: {str(e)[:160]}")

    # Fallback: SavedModel
    print("\n[3/3] Trying SavedModel intermediate...")
    try:
        @tf.function(input_signature=[
            tf.TensorSpec(shape=[1, seq_len, num_channels], dtype=tf.float32)
        ])
        def serving_fn(x):
            return model(x)

        tf.saved_model.save(
            model, SAVED_MODEL_DIR,
            signatures={'serving_default': serving_fn.get_concrete_function()}
        )
        print(f"[SAVED] {SAVED_MODEL_DIR}")

        converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        converter._experimental_lower_tensor_list_ops = False
        tflite_model = converter.convert()
        with open(MODEL_OUTPUT, "wb") as f:
            f.write(tflite_model)
        print(f"[SAVED] {MODEL_OUTPUT} ({len(tflite_model) / 1024:.1f} KB)")
        print("\nDONE.")
    except Exception as e:
        print(f"[FAIL] SavedModel path: {type(e).__name__}: {str(e)[:160]}")
        print("\nIf this also failed, install tf-keras: pip install tf-keras")


if __name__ == "__main__":
    main()
