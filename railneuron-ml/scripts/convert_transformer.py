"""
RailNeuron - Transformer Anomaly Detector .keras -> .tflite converter
Loads existing models/transformer_anomaly.keras and tries multiple
conversion paths. No retraining needed.

Strategy:
  Path 1: Direct keras -> tflite (fails on TF 2.16 + Keras 3 bug)
  Path 2: SavedModel intermediate (failed earlier with _DictWrapper)
  Path 3: Concrete function (worked for LSTM)
  Path 4: Rebuild model + copy weights, then convert (clean graph)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

MODEL_KERAS = "models/transformer_anomaly.keras"
MODEL_OUTPUT = "models/transformer_anomaly.tflite"
SAVED_MODEL_DIR = "models/transformer_saved_model"

IMG_SIZE = 128


def build_transformer_autoencoder():
    """Same architecture as train_transformer.py - for Path 4 weight copy."""
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(inputs)
    x = layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')(x)

    h, w, c = x.shape[1], x.shape[2], x.shape[3]
    x_flat = layers.Reshape((h * w, c))(x)

    attn = layers.MultiHeadAttention(num_heads=4, key_dim=32)(x_flat, x_flat)
    x_flat = layers.Add()([x_flat, attn])
    x_flat = layers.LayerNormalization()(x_flat)

    ffn = layers.Dense(128, activation='relu')(x_flat)
    ffn = layers.Dense(c)(ffn)
    x_flat = layers.Add()([x_flat, ffn])
    x_flat = layers.LayerNormalization()(x_flat)

    x = layers.Reshape((h, w, c))(x_flat)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2DTranspose(16, 3, strides=2, padding='same', activation='relu')(x)
    outputs = layers.Conv2D(1, 3, padding='same', activation='sigmoid')(x)

    model = Model(inputs, outputs, name='transformer_anomaly_detector')
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def try_path_1(model):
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
        print(f"  [FAIL] {type(e).__name__}: {str(e)[:140]}")
        return False


def try_path_2(model):
    print("\n  [Path 2] keras -> SavedModel -> tflite...")
    try:
        @tf.function(input_signature=[
            tf.TensorSpec(shape=[1, IMG_SIZE, IMG_SIZE, 1], dtype=tf.float32)
        ])
        def serving_fn(x):
            return model(x)

        tf.saved_model.save(
            model, SAVED_MODEL_DIR,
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
        print(f"  [FAIL] {type(e).__name__}: {str(e)[:140]}")
        return False


def try_path_3(model):
    print("\n  [Path 3] concrete function -> tflite (the LSTM winner)...")
    try:
        @tf.function(input_signature=[
            tf.TensorSpec(shape=[1, IMG_SIZE, IMG_SIZE, 1], dtype=tf.float32)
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
        print(f"  [FAIL] {type(e).__name__}: {str(e)[:140]}")
        return False


def try_path_4(loaded_model):
    """Rebuild model fresh and copy weights - sidesteps _DictWrapper."""
    print("\n  [Path 4] rebuild + weight transfer -> tflite...")
    try:
        print("    Building fresh model...")
        clean_model = build_transformer_autoencoder()

        print("    Copying weights from loaded model...")
        clean_model.set_weights(loaded_model.get_weights())

        print("    Converting clean model via concrete function...")
        @tf.function(input_signature=[
            tf.TensorSpec(shape=[1, IMG_SIZE, IMG_SIZE, 1], dtype=tf.float32)
        ])
        def model_fn(x):
            return clean_model(x)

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
        print(f"  [FAIL] {type(e).__name__}: {str(e)[:140]}")
        return False


def verify_tflite():
    """Quick sanity check that the .tflite loads and accepts the right shape."""
    print("\n[VERIFY] Loading exported TFLite...")
    interpreter = tf.lite.Interpreter(MODEL_OUTPUT)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    print(f"  Input:  {inp['shape']} {inp['dtype']}")
    print(f"  Output: {out['shape']} {out['dtype']}")

    # Test inference with random input
    test_input = np.random.rand(1, IMG_SIZE, IMG_SIZE, 1).astype(np.float32)
    interpreter.set_tensor(inp['index'], test_input)
    interpreter.invoke()
    test_output = interpreter.get_tensor(out['index'])
    print(f"  Test inference OK. Output shape: {test_output.shape}, range: "
          f"[{test_output.min():.4f}, {test_output.max():.4f}]")


def main():
    print("=" * 60)
    print("RailNeuron - Transformer .keras -> .tflite Converter")
    print("=" * 60)
    print(f"TF version: {tf.__version__}")

    if not os.path.exists(MODEL_KERAS):
        print(f"\n[ERROR] {MODEL_KERAS} not found.")
        print("        Run train_transformer.py first.")
        return

    print(f"\n[1/2] Loading {MODEL_KERAS}...")
    model = tf.keras.models.load_model(MODEL_KERAS)
    print(f"  Loaded. Input shape: {model.input_shape}")
    print(f"  Total params: {model.count_params():,}")

    print(f"\n[2/2] Trying conversion paths...")
    paths = [try_path_1, try_path_2, try_path_3, try_path_4]
    success = False
    for i, path_fn in enumerate(paths, 1):
        if path_fn(model):
            print(f"\n*** SUCCESS via Path {i} ***")
            success = True
            break

    print("\n" + "=" * 60)
    if success:
        verify_tflite()
        print("\nDONE! Transformer converted successfully.")
    else:
        print("ALL 4 PATHS FAILED.")
        print("Fallback: try TF_USE_LEGACY_KERAS=1 with tf-keras installed:")
        print("  pip install tf-keras")
        print('  $env:TF_USE_LEGACY_KERAS="1"; python scripts\\convert_transformer.py')
    print("=" * 60)


if __name__ == "__main__":
    main()
