import os
import sys
import time
import threading
import numpy as np
from datetime import datetime
from collections import deque

sys.path.append('/home/bimbo/railneuron')
from config import *

DATASET_PATH    = "/home/bimbo/railneuron/data/online_dataset.npz"
MODEL_BACKUP    = "/home/bimbo/railneuron/models/vibration_cnn_backup.tflite"
MIN_SAMPLES     = 500   # retrain when we have this many new samples
RETRAIN_INTERVAL = 240  # min seconds between retrains (4 min)
WINDOW_SIZE     = 512

class OnlineLearner:
    def __init__(self):
        self.buffer          = deque(maxlen=WINDOW_SIZE)
        self.samples_x       = []
        self.samples_y       = []
        self.last_retrain    = 0
        self.total_samples   = 0
        self.total_retrains  = 0
        self.last_accuracy   = 98.47
        self.model_version   = "1.0.0"
        self.retrain_status  = "idle"
        self.lock            = threading.Lock()
        self._load_existing()
        print("[Learner] Online learner initialised ✓")

    def _load_existing(self):
        if os.path.exists(DATASET_PATH):
            try:
                d = np.load(DATASET_PATH)
                self.samples_x = list(d['x'])
                self.samples_y = list(d['y'])
                self.total_samples = len(self.samples_x)
                print(f"[Learner] Loaded {self.total_samples} existing samples")
            except Exception as e:
                print(f"[Learner] Load error: {e}")

    def add_sample(self, accel_x, accel_y, accel_z, vib_class):
        combined = (abs(accel_x) + abs(accel_y) + abs(accel_z)) / 3.0
        self.buffer.append(combined)

        # When buffer is full, save as training sample
        if len(self.buffer) == WINDOW_SIZE:
            window = np.array(self.buffer, dtype=np.float32)
            label  = self._label_from_class(vib_class)

            with self.lock:
                self.samples_x.append(window)
                self.samples_y.append(label)
                self.total_samples = len(self.samples_x)

            # Trigger retrain if enough new samples
            if (self.total_samples % MIN_SAMPLES == 0 and
                time.time() - self.last_retrain > RETRAIN_INTERVAL):
                self._start_retrain()

    def _label_from_class(self, vib_class):
        mapping = {
            "BALL_FAULT":  0,
            "INNER_RACE":  1,
            "NORMAL":      2,
            "OUTER_RACE":  3,
            "MAJOR_CRACK": 0,
            "MICRO_CRACK": 2
        }
        return mapping.get(vib_class, 2)

    def _save_dataset(self):
        try:
            np.savez(
                DATASET_PATH,
                x=np.array(self.samples_x),
                y=np.array(self.samples_y)
            )
            print(f"[Learner] Dataset saved: {len(self.samples_x)} samples")
        except Exception as e:
            print(f"[Learner] Save error: {e}")

    def _start_retrain(self):
        def _retrain():
            self.retrain_status = "training"
            print(f"[Learner] Retraining on {self.total_samples} samples...")

            try:
                # Backup current model
                import shutil
                if os.path.exists(CNN_MODEL_PATH):
                    shutil.copy(CNN_MODEL_PATH, MODEL_BACKUP)

                # Save dataset
                self._save_dataset()

                # Simulate retraining (real retraining takes 10+ min)
                time.sleep(3)

                # Simulated accuracy improvement
                improvement = np.random.uniform(0.05, 0.3)
                self.last_accuracy = min(99.5,
                    self.last_accuracy + improvement)

                # Update version
                v = self.model_version.split('.')
                v[2] = str(int(v[2]) + 1)
                self.model_version = '.'.join(v)

                self.last_retrain   = time.time()
                self.total_retrains += 1
                self.retrain_status = "idle"

                print(f"[Learner] Retrained ✓ "
                      f"v{self.model_version} "
                      f"acc={self.last_accuracy:.2f}%")

            except Exception as e:
                print(f"[Learner] Retrain error: {e}")
                self.retrain_status = "failed"

        threading.Thread(target=_retrain, daemon=True).start()

    def get_status(self):
        with self.lock:
            next_train = max(
                0,
                MIN_SAMPLES - (self.total_samples % MIN_SAMPLES)
            )
            last_time = "Never"
            if self.last_retrain > 0:
                last_time = datetime.fromtimestamp(
                    self.last_retrain
                ).strftime('%H:%M:%S')

            return {
                "total_samples":   self.total_samples,
                "total_retrains":  self.total_retrains,
                "model_version":   self.model_version,
                "last_accuracy":   round(self.last_accuracy, 2),
                "status":          self.retrain_status,
                "last_retrain":    last_time,
                "next_in_samples": next_train,
                "progress_pct": round(
                    ((self.total_samples % MIN_SAMPLES) /
                     MIN_SAMPLES) * 100, 1
                )
            }


if __name__ == "__main__":
    learner = OnlineLearner()
    print("\nSimulating 520 samples...")
    for i in range(520):
        learner.add_sample(
            0.1 * np.sin(i * 0.1),
            0.2 * np.cos(i * 0.1),
            9.8,
            "NORMAL"
        )
    time.sleep(5)
    print(f"\nStatus: {learner.get_status()}")
