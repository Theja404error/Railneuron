import tensorflow as tf
import numpy as np
import os

MODEL_OUT = r"C:\railneuron-ml\models"

print("Loading saved Keras model...")
model = tf.keras.models.load_model(
    os.path.join(MODEL_OUT, 'vibration_cnn.keras')
)

print("Re-exporting with compatibility flags...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations        = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]
converter._experimental_lower_tensor_list_ops = False

tflite_model = converter.convert()

out_path = os.path.join(MODEL_OUT, 'vibration_cnn.tflite')
with open(out_path, 'wb') as f:
    f.write(tflite_model)

size = os.path.getsize(out_path) / 1024
print(f"Re-exported → {out_path}")
print(f"Size: {size:.1f} KB")