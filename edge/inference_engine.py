import numpy as np
import tensorflow as tf
import joblib
import os
import sys
sys.path.append('/home/bimbo/railneuron')
from config import *

Interpreter = tf.lite.Interpreter

MODELS_DIR = '/home/bimbo/railneuron/models'


class InferenceEngine:
    def __init__(self):
        # Existing (v1) models
        self.cnn_model         = None
        self.autoencoder_model = None
        self.cnn_classes       = None
        self.ae_threshold      = None
        self.ae_scaler_min     = None
        self.ae_scaler_scale   = None

        # NEW (v2) models
        self.rf_model            = None
        self.rf_features         = None
        self.lstm_model          = None
        self.lstm_scaler         = None  # [data_min, data_max]
        self.yolo_model          = None
        self.yolo_input_size     = 640
        self.transformer_model   = None
        self.transformer_thresh  = None
        self.transformer_size    = 128

        # Buffers
        self.vibration_buffer  = []
        self.lstm_buffer       = []  # 50 samples for LSTM

        self._load_models()

    # =====================================================
    # MODEL LOADING
    # =====================================================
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

        # ── Random Forest (Sensor Fusion Classifier) ───────
        try:
            rf_path = os.path.join(MODELS_DIR, 'random_forest.pkl')
            self.rf_model    = joblib.load(rf_path)
            self.rf_features = np.load(
                os.path.join(MODELS_DIR, 'rf_features.npy'),
                allow_pickle=True
            )
            print(f"[InferenceEngine] Random Forest loaded ✓  Features: {len(self.rf_features)}")
        except Exception as e:
            print(f"[InferenceEngine] Random Forest not loaded: {e}")

        # ── LSTM (Time-series Predictor) ───────────────────
        try:
            lstm_path = os.path.join(MODELS_DIR, 'lstm_predictor.tflite')
            self.lstm_model = Interpreter(model_path=lstm_path)
            self.lstm_model.allocate_tensors()
            self.lstm_scaler = np.load(os.path.join(MODELS_DIR, 'lstm_scaler.npy'))
            print(f"[InferenceEngine] LSTM loaded ✓  Scaler: [{self.lstm_scaler[0]:.4f}, {self.lstm_scaler[1]:.4f}]")
        except Exception as e:
            print(f"[InferenceEngine] LSTM not loaded: {e}")

        # ── YOLOv8 (Crack Detection) ───────────────────────
        try:
            yolo_path = os.path.join(MODELS_DIR, 'yolov8_railway.tflite')
            self.yolo_model = Interpreter(model_path=yolo_path)
            self.yolo_model.allocate_tensors()
            yolo_in = self.yolo_model.get_input_details()[0]
            self.yolo_input_size = yolo_in['shape'][1]  # usually 640
            print(f"[InferenceEngine] YOLOv8 loaded ✓  Input: {self.yolo_input_size}x{self.yolo_input_size}")
        except Exception as e:
            print(f"[InferenceEngine] YOLOv8 not loaded: {e}")

        # ── Transformer (Surface Anomaly) ──────────────────
        try:
            tf_path = os.path.join(MODELS_DIR, 'transformer_anomaly.tflite')
            self.transformer_model = Interpreter(model_path=tf_path)
            self.transformer_model.allocate_tensors()
            self.transformer_thresh = float(
                np.load(os.path.join(MODELS_DIR, 'transformer_threshold.npy'))[0]
            )
            tf_in = self.transformer_model.get_input_details()[0]
            self.transformer_size = tf_in['shape'][1]  # usually 128
            print(f"[InferenceEngine] Transformer loaded ✓  Threshold: {self.transformer_thresh:.6f}")
        except Exception as e:
            print(f"[InferenceEngine] Transformer not loaded: {e}")

    # =====================================================
    # FEATURE EXTRACTION (shared)
    # =====================================================
    def _extract_features(self, window):
        """Extract 7 features for autoencoder."""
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

    def _extract_rf_features(self, window):
        """Extract 12 features for Random Forest (matches training)."""
        w = np.array(window, dtype=np.float32)
        return np.array([
            np.mean(w),
            np.std(w),
            np.max(w),
            np.min(w),
            np.median(w),
            np.percentile(w, 25),
            np.percentile(w, 75),
            np.sqrt(np.mean(w**2)),                              # RMS
            np.mean(np.abs(w)),
            np.max(np.abs(w)) / (np.sqrt(np.mean(w**2)) + 1e-9), # Crest
            np.mean(w**4) / (np.mean(w**2)**2 + 1e-9),           # Kurtosis
            np.mean(w**3) / (np.std(w)**3 + 1e-9),               # Skewness
        ], dtype=np.float32)

    # =====================================================
    # 1) VIBRATION CNN (existing)
    # =====================================================
    def classify_vibration(self, magnitude, accel_x, accel_y, accel_z):
        combined = (abs(accel_x) + abs(accel_y) + abs(accel_z)) / 3.0
        self.vibration_buffer.append(combined)
        if len(self.vibration_buffer) > SAMPLE_WINDOW:
            self.vibration_buffer.pop(0)

        # Feed LSTM buffer too (last 50 samples)
        self.lstm_buffer.append(combined)
        if len(self.lstm_buffer) > 50:
            self.lstm_buffer.pop(0)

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

    # =====================================================
    # 2) AUTOENCODER (existing)
    # =====================================================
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

        diff       = abs(temperature - ambient)
        is_anomaly = (temperature > TEMP_THRESHOLD_HIGH or
                      temperature < TEMP_THRESHOLD_LOW  or
                      diff > 30 or magnitude > VIBRATION_THRESHOLD)
        return is_anomaly, round(diff / 100.0, 4)

    # =====================================================
    # 3) RANDOM FOREST (NEW) — Fault classification
    # =====================================================
    def classify_fault_rf(self):
        """4-class: Normal / Ball Fault / Inner Race / Outer Race."""
        CLASS_NAMES = ["NORMAL", "BALL_FAULT", "INNER_RACE", "OUTER_RACE"]
        if self.rf_model is None or len(self.vibration_buffer) < 1024:
            return "NORMAL", 0.0

        try:
            window = self.vibration_buffer[-1024:]
            feats  = self._extract_rf_features(window).reshape(1, -1)
            label_idx = int(self.rf_model.predict(feats)[0])
            confidence = float(np.max(self.rf_model.predict_proba(feats)[0]))
            return CLASS_NAMES[label_idx], confidence
        except Exception as e:
            print(f"[InferenceEngine] Random Forest error: {e}")
            return "NORMAL", 0.0

    # =====================================================
    # 4) LSTM (NEW) — Predict next vibration value
    # =====================================================
    def predict_next_vibration(self):
        """Returns (predicted_value, prediction_error). Big error = anomaly."""
        if self.lstm_model is None or len(self.lstm_buffer) < 50:
            return 0.0, 0.0

        try:
            # Normalize using saved scaler
            seq = np.array(self.lstm_buffer[-50:], dtype=np.float32)
            data_min, data_max = self.lstm_scaler[0], self.lstm_scaler[1]
            scaled = (seq - data_min) / (data_max - data_min + 1e-9)
            scaled = np.clip(scaled, 0, 1).reshape(1, 50, 1).astype(np.float32)

            inp_d = self.lstm_model.get_input_details()
            out_d = self.lstm_model.get_output_details()
            self.lstm_model.set_tensor(inp_d[0]['index'], scaled)
            self.lstm_model.invoke()
            pred_scaled = self.lstm_model.get_tensor(out_d[0]['index'])

            # De-normalize prediction
            pred = float(pred_scaled[0][0]) * (data_max - data_min) + data_min

            # Error against actual current value (basic anomaly indicator)
            actual = self.lstm_buffer[-1]
            error  = abs(pred - actual)
            return round(pred, 4), round(error, 4)
        except Exception as e:
            print(f"[InferenceEngine] LSTM error: {e}")
            return 0.0, 0.0

    # =====================================================
    # 5) YOLOv8 (NEW) — Crack detection in camera frames
    # =====================================================
    def detect_cracks_yolo(self, frame, conf_threshold=0.4):
        """frame: HxWx3 numpy uint8. Returns list of (x1, y1, x2, y2, conf)."""
        if self.yolo_model is None or frame is None:
            return []

        try:
            import cv2
            h_orig, w_orig = frame.shape[:2]
            sz = self.yolo_input_size

            # Letterbox resize (preserves aspect ratio)
            scale = min(sz / w_orig, sz / h_orig)
            new_w, new_h = int(w_orig * scale), int(h_orig * scale)
            resized = cv2.resize(frame, (new_w, new_h))

            # Pad to sz x sz
            top  = (sz - new_h) // 2
            left = (sz - new_w) // 2
            padded = np.full((sz, sz, 3), 114, dtype=np.uint8)
            padded[top:top+new_h, left:left+new_w] = resized

            # Normalize: BGR→RGB if needed, /255
            img = padded.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)

            inp_d = self.yolo_model.get_input_details()
            out_d = self.yolo_model.get_output_details()
            self.yolo_model.set_tensor(inp_d[0]['index'], img)
            self.yolo_model.invoke()
            output = self.yolo_model.get_tensor(out_d[0]['index'])

            # YOLOv8 TFLite output shape: (1, 5, N) where 5 = [x, y, w, h, conf]
            # Reshape and filter
            boxes = []
            preds = output[0]  # shape (5, N) for single-class
            if preds.shape[0] == 5:  # transposed: (5, N)
                preds = preds.T  # → (N, 5)
            for det in preds:
                x, y, bw, bh, conf = det[:5]
                if conf > conf_threshold:
                    # Convert center-format → corners (in input space)
                    x1 = (x - bw/2) * sz
                    y1 = (y - bh/2) * sz
                    x2 = (x + bw/2) * sz
                    y2 = (y + bh/2) * sz
                    # Map back to original image coords
                    x1 = max(0, int((x1 - left) / scale))
                    y1 = max(0, int((y1 - top)  / scale))
                    x2 = min(w_orig, int((x2 - left) / scale))
                    y2 = min(h_orig, int((y2 - top)  / scale))
                    boxes.append((x1, y1, x2, y2, float(conf)))
            return boxes
        except Exception as e:
            print(f"[InferenceEngine] YOLOv8 error: {e}")
            return []

    # =====================================================
    # 6) TRANSFORMER (NEW) — Surface anomaly via reconstruction
    # =====================================================
    def detect_surface_anomaly(self, frame):
        """Returns (is_anomaly, score). Uses reconstruction error vs threshold."""
        if self.transformer_model is None or frame is None:
            return False, 0.0

        try:
            import cv2
            sz = self.transformer_size

            # Resize + grayscale + normalize
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            resized = cv2.resize(gray, (sz, sz)).astype(np.float32) / 255.0
            inp = resized.reshape(1, sz, sz, 1).astype(np.float32)

            inp_d = self.transformer_model.get_input_details()
            out_d = self.transformer_model.get_output_details()
            self.transformer_model.set_tensor(inp_d[0]['index'], inp)
            self.transformer_model.invoke()
            recon = self.transformer_model.get_tensor(out_d[0]['index'])

            score      = float(np.mean((inp - recon) ** 2))
            is_anomaly = score > self.transformer_thresh
            return is_anomaly, round(score, 6)
        except Exception as e:
            print(f"[InferenceEngine] Transformer error: {e}")
            return False, 0.0

    # =====================================================
    # RUL (existing)
    # =====================================================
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

    # =====================================================
    # COMBINED INFERENCE
    # =====================================================
    def run_all(self, data, frame=None):
        """
        data:  dict with magnitude, accel_x/y/z, temperature, ambient
        frame: optional camera frame (HxWx3 numpy uint8)
        """
        # 1. Vibration CNN (also fills buffers)
        vib_class, vib_conf = self.classify_vibration(
            data["magnitude"], data["accel_x"],
            data["accel_y"],  data["accel_z"]
        )

        # 2. Thermal/anomaly autoencoder
        is_anomaly, ae_score = self.detect_anomaly(
            data["magnitude"], data["accel_x"],
            data["accel_y"],   data["accel_z"],
            data["temperature"], data["ambient"]
        )

        # 3. Random Forest fault classifier
        rf_class, rf_conf = self.classify_fault_rf()

        # 4. LSTM next-value prediction
        lstm_pred, lstm_err = self.predict_next_vibration()

        # 5+6. Vision models (only if frame supplied)
        cracks         = []
        surface_anom   = False
        surface_score  = 0.0
        if frame is not None:
            cracks = self.detect_cracks_yolo(frame)
            surface_anom, surface_score = self.detect_surface_anomaly(frame)

        return {
            # v1 (existing keys — keep dashboard backward compatible)
            "vibration_class":   vib_class,
            "vib_confidence":    round(vib_conf, 3),
            "thermal_anomaly":   is_anomaly,
            "thermal_score":     ae_score,
            # v2 (new keys)
            "rf_fault_class":    rf_class,
            "rf_confidence":     round(rf_conf, 3),
            "lstm_prediction":   lstm_pred,
            "lstm_error":        lstm_err,
            "crack_count":       len(cracks),
            "crack_boxes":       cracks,
            "surface_anomaly":   surface_anom,
            "surface_score":     surface_score,
        }


# =====================================================
# SELF-TEST
# =====================================================
if __name__ == "__main__":
    engine = InferenceEngine()

    print("\n--- Simulating 1024 samples to fill buffers ---")
    for i in range(1024):
        engine.vibration_buffer.append(0.1 + 0.05 * np.sin(i * 0.1))
        engine.lstm_buffer.append(0.1 + 0.05 * np.sin(i * 0.1))
    if len(engine.vibration_buffer) > SAMPLE_WINDOW:
        engine.vibration_buffer = engine.vibration_buffer[-SAMPLE_WINDOW:]
    if len(engine.lstm_buffer) > 50:
        engine.lstm_buffer = engine.lstm_buffer[-50:]

    test_normal = {
        "magnitude":   0.4,  "accel_x": 0.1,
        "accel_y":     0.2,  "accel_z": 9.8,
        "temperature": 35.0, "ambient": 28.0
    }
    print("\n=== Normal sample ===")
    r = engine.run_all(test_normal)
    for k, v in r.items():
        print(f"  {k}: {v}")

    # Fault test
    for i in range(1024):
        engine.vibration_buffer.append(3.0 + np.random.randn() * 0.5)
    engine.vibration_buffer = engine.vibration_buffer[-SAMPLE_WINDOW:]
    for i in range(50):
        engine.lstm_buffer.append(3.0 + np.random.randn() * 0.5)
    engine.lstm_buffer = engine.lstm_buffer[-50:]

    test_fault = {
        "magnitude":   3.5,  "accel_x": 2.1,
        "accel_y":     1.8,  "accel_z": 2.2,
        "temperature": 72.0, "ambient": 28.0
    }
    print("\n=== Fault sample ===")
    r2 = engine.run_all(test_fault)
    for k, v in r2.items():
        print(f"  {k}: {v}")

    history = [0.3, 0.4, 0.5, 0.8, 1.2, 1.5, 1.8, 2.1, 2.3, 2.6]
    print(f"\nRUL estimate: {engine.estimate_rul(history)} days")
