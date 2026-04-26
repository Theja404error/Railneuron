import numpy as np
import tensorflow as tf
import sys
sys.path.append('/home/bimbo/railneuron')
from config import *

Interpreter = tf.lite.Interpreter

class InferenceEngine:
    def __init__(self):
        self.cnn_model         = None
        self.autoencoder_model = None
        self.cnn_classes       = None
        self.ae_threshold      = None
        self.ae_scaler_min     = None
        self.ae_scaler_scale   = None
        self.vibration_buffer  = []
        self._load_models()

    def _load_models(self):
        # ── 1D-CNN ──────────────────────────────────────────
        try:
            self.cnn_model = Interpreter(model_path=CNN_MODEL_PATH)
            self.cnn_model.allocate_tensors()
            self.cnn_classes = np.load(
                CNN_MODEL_PATH.replace('vibration_cnn.tflite', 'cnn_classes.npy'),
                allow_pickle=True
            )
            print(f"[InferenceEngine] 1D-CNN loaded ✓  Classes: {list(self.cnn_classes)}")
        except Exception as e:
            print(f"[InferenceEngine] CNN not loaded — fallback: {e}")

        # ── Autoencoder ─────────────────────────────────────
        try:
            self.autoencoder_model = Interpreter(model_path=AUTOENCODER_MODEL_PATH)
            self.autoencoder_model.allocate_tensors()

            ae_dir = AUTOENCODER_MODEL_PATH.replace('autoencoder.tflite', '')
            self.ae_threshold    = float(np.load(ae_dir + 'ae_threshold.npy'))
            self.ae_scaler_min   = np.load(ae_dir + 'ae_scaler_min.npy')
            self.ae_scaler_scale = np.load(ae_dir + 'ae_scaler_scale.npy')

            print(f"[InferenceEngine] Autoencoder loaded ✓  Threshold: {self.ae_threshold:.6f}")
        except Exception as e:
            print(f"[InferenceEngine] Autoencoder not loaded — fallback: {e}")

    def _extract_features(self, window):
        w        = np.array(window, dtype=np.float32)
        rms      = np.sqrt(np.mean(w**2))
        peak     = np.max(np.abs(w))
        kurtosis = np.mean((w - np.mean(w))**4) / (np.std(w)**4 + 1e-8)
        crest    = peak / (rms + 1e-8)
        std      = np.std(w)
        mean_abs = np.mean(np.abs(w))
        skew     = np.mean((w - np.mean(w))**3) / (std**3 + 1e-8)
        return np.array([rms, peak, kurtosis, crest, std, mean_abs, skew],
                        dtype=np.float32)

    def classify_vibration(self, magnitude, accel_x, accel_y, accel_z):
        combined = (abs(accel_x) + abs(accel_y) + abs(accel_z)) / 3.0
        self.vibration_buffer.append(combined)
        if len(self.vibration_buffer) > SAMPLE_WINDOW:
            self.vibration_buffer.pop(0)

        # Use real CNN model
        if self.cnn_model and len(self.vibration_buffer) == SAMPLE_WINDOW:
            try:
                inp_details  = self.cnn_model.get_input_details()
                outp_details = self.cnn_model.get_output_details()

                input_data = np.array(
                    self.vibration_buffer, dtype=np.float32
                ).reshape(1, SAMPLE_WINDOW, 1)

                self.cnn_model.set_tensor(inp_details[0]['index'], input_data)
                self.cnn_model.invoke()
                output = self.cnn_model.get_tensor(outp_details[0]['index'])

                label_idx  = int(np.argmax(output))
                confidence = float(np.max(output))
                label      = self.cnn_classes[label_idx]
                return label, confidence

            except Exception as e:
                print(f"[InferenceEngine] CNN inference error: {e}")

        # Threshold fallback
        if magnitude > 3.0:
            return "MAJOR_CRACK",   0.95
        elif magnitude > VIBRATION_THRESHOLD:
            return "MICRO_CRACK",   0.80
        elif magnitude > 1.5:
            return "BALL_FAULT",    0.65
        else:
            return "NORMAL",        0.99

    def detect_anomaly(self, magnitude, accel_x, accel_y, accel_z,
                       temperature, ambient):
        if (self.autoencoder_model is not None and
                self.ae_scaler_min is not None and
                len(self.vibration_buffer) >= 10):
            try:
                window = self.vibration_buffer[-min(512, len(self.vibration_buffer)):]
                feats  = self._extract_features(window)

                scaled = (feats - self.ae_scaler_min) * self.ae_scaler_scale
                scaled = np.clip(scaled, 0, 1).reshape(1, 7).astype(np.float32)

                inp_d  = self.autoencoder_model.get_input_details()
                out_d  = self.autoencoder_model.get_output_details()
                self.autoencoder_model.set_tensor(inp_d[0]['index'], scaled)
                self.autoencoder_model.invoke()
                recon  = self.autoencoder_model.get_tensor(out_d[0]['index'])

                score      = float(np.mean((scaled - recon) ** 2))
                is_anomaly = score > self.ae_threshold
                return is_anomaly, round(score, 6)

            except Exception as e:
                print(f"[InferenceEngine] Autoencoder error: {e}")

        # Threshold fallback
        diff       = abs(temperature - ambient)
        is_anomaly = (temperature > TEMP_THRESHOLD_HIGH or
                      temperature < TEMP_THRESHOLD_LOW  or
                      diff > 30 or magnitude > VIBRATION_THRESHOLD)
        return is_anomaly, round(diff / 100.0, 4)

    def estimate_rul(self, magnitude_history):
        if len(magnitude_history) < 10:
            return 999
        recent_avg = np.mean(magnitude_history[-10:])
        if recent_avg < 0.5:   return 365
        elif recent_avg < 1.0: return 180
        elif recent_avg < 1.5: return 90
        elif recent_avg < 2.0: return 30
        elif recent_avg < 2.5: return 7
        else:                  return 1

    def run_all(self, data):
        vib_class, vib_conf = self.classify_vibration(
            data["magnitude"],
            data["accel_x"],
            data["accel_y"],
            data["accel_z"]
        )
        is_anomaly, ae_score = self.detect_anomaly(
            data["magnitude"],
            data["accel_x"],
            data["accel_y"],
            data["accel_z"],
            data["temperature"],
            data["ambient"]
        )
        return {
            "vibration_class":  vib_class,
            "vib_confidence":   round(vib_conf, 3),
            "thermal_anomaly":  is_anomaly,
            "thermal_score":    ae_score,
        }


if __name__ == "__main__":
    engine = InferenceEngine()

    print("\n--- Simulating 520 samples to fill buffer ---")
    for i in range(520):
        engine.vibration_buffer.append(0.1 + 0.05 * np.sin(i * 0.1))
    if len(engine.vibration_buffer) > SAMPLE_WINDOW:
        engine.vibration_buffer = engine.vibration_buffer[-SAMPLE_WINDOW:]

    # Normal test
    test_normal = {
        "magnitude":   0.4,  "accel_x": 0.1,
        "accel_y":     0.2,  "accel_z": 9.8,
        "temperature": 35.0, "ambient": 28.0
    }
    r = engine.run_all(test_normal)
    print(f"\nNormal  — {r['vibration_class']} "
          f"({r['vib_confidence']*100:.1f}%) | "
          f"Anomaly: {r['thermal_anomaly']} "
          f"(score: {r['thermal_score']})")

    # Fault test
    for i in range(SAMPLE_WINDOW):
        engine.vibration_buffer.append(3.0 + np.random.randn() * 0.5)
    engine.vibration_buffer = engine.vibration_buffer[-SAMPLE_WINDOW:]

    test_fault = {
        "magnitude":   3.5,  "accel_x": 2.1,
        "accel_y":     1.8,  "accel_z": 2.2,
        "temperature": 72.0, "ambient": 28.0
    }
    r2 = engine.run_all(test_fault)
    print(f"Fault   — {r2['vibration_class']} "
          f"({r2['vib_confidence']*100:.1f}%) | "
          f"Anomaly: {r2['thermal_anomaly']} "
          f"(score: {r2['thermal_score']})")

    history = [0.3, 0.4, 0.5, 0.8, 1.2, 1.5, 1.8, 2.1, 2.3, 2.6]
    print(f"RUL     — {engine.estimate_rul(history)} days")
