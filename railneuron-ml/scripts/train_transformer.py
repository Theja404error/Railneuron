"""
RailNeuron - Convert Transformer to TFLite (standalone)
Trains the model AND converts via SavedModel (bypasses TF 2.16 + Keras 3 bug)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
from glob import glob

DATASET_PATH = "datasets/mvtec_anomaly_detection"
CATEGORY = "bottle"
MODEL_KERAS = "models/transformer_anomaly.keras"
MODEL_OUTPUT = "models/transformer_anomaly.tflite"
THRESHOLD_OUTPUT = "models/transformer_threshold.npy"
PLOT_OUTPUT = "outputs/transformer_loss.png"
SAVED_MODEL_DIR = "models/transformer_saved_model"

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 30


def load_images(folder, target_size=IMG_SIZE):
    images = []
    for ext in ['*.png', '*.jpg']:
        for filepath in sorted(glob(os.path.join(folder, ext))):
            img = load_img(filepath, target_size=(target_size, target_size), color_mode='grayscale')
            img_array = img_to_array(img) / 255.0
            images.append(img_array)
    return np.array(images)


def load_mvtec_data():
    train_dir = os.path.join(DATASET_PATH, CATEGORY, "train", "good")
    test_dir = os.path.join(DATASET_PATH, CATEGORY, "test")
    if not os.path.exists(train_dir):
        print(f"[ERROR] Train directory not found: {train_dir}")
        return None, None, None
    print(f"[OK] Using category: {CATEGORY}")
    print(f"  Loading train images...")
    X_train = load_images(train_dir)
    print(f"  Train shape: {X_train.shape}")
    X_test, y_test = [], []
    if os.path.exists(test_dir):
        for subfolder in sorted(os.listdir(test_dir)):
            sub_path = os.path.join(test_dir, subfolder)
            if os.path.isdir(sub_path):
                imgs = load_images(sub_path)
                label = 0 if subfolder == "good" else 1
                X_test.extend(imgs)
                y_test.extend([label] * len(imgs))
                print(f"  {subfolder}: {len(imgs)} images (label={label})")
    return X_train, np.array(X_test), np.array(y_test)


def build_transformer_autoencoder():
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


def main():
    print("=" * 60)
    print("RailNeuron - Transformer Anomaly Detector Training")
    print("=" * 60)

    print("\n[1/6] Loading MVTec AD data...")
    X_train, X_test, y_test = load_mvtec_data()
    if X_train is None:
        return

    print("\n[2/6] Building Transformer Autoencoder...")
    model = build_transformer_autoencoder()

    print(f"\n[3/6] Training for {EPOCHS} epochs...")
    history = model.fit(
        X_train, X_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=1
    )

    print("\n[4/6] Computing anomaly threshold...")
    if len(X_test) > 0:
        reconstructions = model.predict(X_test, verbose=0)
        errors = np.mean((X_test - reconstructions) ** 2, axis=(1, 2, 3))
        good_errors = errors[y_test == 0]
        threshold = float(np.percentile(good_errors, 95))
        anomaly_errors = errors[y_test == 1]
        print(f"  Threshold: {threshold:.6f}")
        print(f"  Mean error (good):     {np.mean(good_errors):.6f}")
        print(f"  Mean error (anomaly):  {np.mean(anomaly_errors):.6f}")
        print(f"  Detection rate (good): {np.mean(good_errors < threshold)*100:.1f}%")
        print(f"  Detection rate (bad):  {np.mean(anomaly_errors > threshold)*100:.1f}%")
    else:
        threshold = float(np.percentile(history.history['val_loss'], 95))

    print("\n[5/6] Saving Keras model + threshold...")
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_KERAS)
    print(f"[SAVED] {MODEL_KERAS}")
    np.save(THRESHOLD_OUTPUT, np.array([threshold]))
    print(f"[SAVED] {THRESHOLD_OUTPUT}")

    print("\n[6/6] Converting to TFLite via SavedModel (workaround)...")
    try:
        @tf.function(input_signature=[tf.TensorSpec(shape=[1, IMG_SIZE, IMG_SIZE, 1], dtype=tf.float32)])
        def serving_fn(x):
            return model(x)

        tf.saved_model.save(
            model,
            SAVED_MODEL_DIR,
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
    except Exception as e:
        print(f"[WARN] TFLite conversion failed: {e}")
        print(f"[OK] Keras model saved at {MODEL_KERAS}")

    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Transformer Autoencoder Training')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_OUTPUT, dpi=120)
    print(f"[SAVED] {PLOT_OUTPUT}")

    print("\n" + "=" * 60)
    print("DONE! Transformer trained successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()