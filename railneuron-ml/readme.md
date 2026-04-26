# RailNeuron — AI Model Training

This folder contains the machine learning code used to train the models that run on the RailNeuron edge device (Raspberry Pi 4B).

The models are trained on a laptop (with GPU/CPU), exported as TensorFlow Lite (`.tflite`) files, and then deployed to the RPi for on-device inference.

---

## Models Trained

### 1. 1D-CNN Vibration Classifier

- **Purpose:** Classify rail bearing faults from vibration data
- **Dataset:** CWRU Bearing Dataset (Case Western Reserve University)
- **Classes:** `BALL_FAULT`, `INNER_RACE`, `NORMAL`, `OUTER_RACE`
- **Accuracy:** **98.47%** on test set
- **Input:** 512-sample vibration window (1D array)
- **Output:** 4-class probability distribution
- **Architecture:** 1D Convolutional Neural Network
- **Output File:** `vibration_cnn.tflite` (~71 KB)

### 2. Autoencoder Anomaly Detector

- **Purpose:** Unsupervised detection of abnormal vibration patterns
- **Method:** Reconstruction error threshold
- **Threshold:** 0.012793 (95th percentile of normal data)
- **Features Used:** RMS, Peak, Kurtosis, Crest Factor, Std, Mean Absolute, Skewness
- **Detection Rate:** 98.3% true positive
- **False Alarm Rate:** ~5%
- **Output File:** `autoencoder.tflite` (~11 KB)

---

## Folder Contents

# File Tree: railneuron-ml
```
├── 📁 .history
│   ├── 📁 scripts
│   │   ├── 🐍 fix_export_20260418132915.py
│   │   ├── 🐍 fix_export_20260418132922.py
│   │   ├── 🐍 train_1dcnn_20260418114932.py
│   │   ├── 🐍 train_1dcnn_20260418114940.py
│   │   ├── 🐍 train_autoencoder_20260418115628.py
│   │   └── 🐍 train_autoencoder_20260418115638.py
│   ├── 📝 placement_real_time_20260426150610.md
│   ├── 📝 placement_real_time_20260426150614.md
│   ├── 📝 readme_20260426150650.md
│   └── 📝 readme_20260426150654.md
├── 📁 datasets
│   └── 📁 cwru
│       ├── 📄 B007_1_123.mat
│       ├── 📄 B014_1_190.mat
│       ├── 📄 B021_1_227.mat
│       ├── 📄 IR007_1_110.mat
│       ├── 📄 IR014_1_175.mat
│       ├── 📄 IR021_1_214.mat
│       ├── 📄 OR007_6_1_136.mat
│       ├── 📄 OR014_6_1_202.mat
│       ├── 📄 OR021_6_1_239.mat
│       └── 📄 Time_Normal_1_098.mat
├── 📁 models
│   ├── 📄 ae_scaler_min.npy
│   ├── 📄 ae_scaler_scale.npy
│   ├── 📄 ae_threshold.npy
│   ├── 📄 autoencoder.keras
│   ├── 📄 autoencoder.tflite
│   ├── 🖼️ autoencoder_results.png
│   ├── 📄 cnn_classes.npy
│   ├── 🖼️ training_results.png
│   ├── 📄 vibration_cnn.keras
│   └── 📄 vibration_cnn.tflite
├── 📁 scripts
│   ├── 🐍 fix_export.py
│   ├── 🐍 train_1dcnn.py
│   └── 🐍 train_autoencoder.py
├── 📝 placement_real_time.md
```

---

## Setup (on Laptop)

### Requirements

- Python 3.10 or 3.11
- Windows / Linux / Mac
- 4 GB RAM minimum
- GPU optional (speeds up training)

### Install Dependencies

```bash
cd ai_model
python -m venv venv
source venv/bin/activate         # Linux/Mac
venv\Scripts\activate            # Windows

pip install tensorflow numpy pandas scipy scikit-learn matplotlib
```

### Download CWRU Dataset

1. Go to: https://engineering.case.edu/bearingdatacenter
2. Download bearing fault data (12 kHz drive end)
3. Extract `.mat` files to `ai_model/dataset/cwru/`

---

## Training Process

### Step 1 — Preprocess Data

```bash
python data_preprocessing.py
```

This loads raw `.mat` files, applies sliding window (size=512, stride=256), and saves processed numpy arrays.

**Output:** 18,989 windows across 4 classes

### Step 2 — Train 1D-CNN

```bash
python train_1dcnn.py
```

**Training time:** ~10-15 minutes on CPU, ~3 minutes on GPU

**Output:**
- `vibration_cnn.h5` (Keras model)
- `vibration_cnn.tflite` (deployed to RPi)
- Training accuracy/loss plots

### Step 3 — Train Autoencoder

```bash
python train_autoencoder.py
```

**Training time:** ~5-10 minutes

**Output:**
- `autoencoder.tflite`
- `ae_threshold.npy`
- Reconstruction error distribution plot

### Step 4 — Fix TFLite Export (if needed)

```bash
python fix_export.py
```

This handles the SELECT_TF_OPS flag issue that can occur during TFLite conversion for newer TF versions.

---

## Model Architecture

### 1D-CNN

Input (512, 1)
↓
Conv1D(32, kernel=8) + ReLU + MaxPool
↓
Conv1D(64, kernel=8) + ReLU + MaxPool
↓
Conv1D(128, kernel=8) + ReLU + MaxPool
↓
Flatten + Dropout(0.5)
↓
Dense(64) + ReLU
↓
Dense(4) + Softmax

### Autoencoder

Input (7 features)
↓
Dense(16) + ReLU         ← Encoder
↓
Dense(8) + ReLU          ← Bottleneck
↓
Dense(16) + ReLU         ← Decoder
↓
Dense(7)                 ← Output (reconstruction)

---

## Deployment to Raspberry Pi

After training, copy the `.tflite` files and metadata to the RPi:

```bash
scp models_output/*.tflite bimbo@192.168.137.182:/home/bimbo/railneuron/models/
scp models_output/*.npy bimbo@192.168.137.182:/home/bimbo/railneuron/models/
```

Then on RPi, the inference engine (`edge/inference_engine.py`) loads these models automatically.

---

## Performance Metrics

| Metric | Value |
|---|---|
| CNN Training Accuracy | 99.21% |
| CNN Test Accuracy | **98.47%** |
| CNN Inference Time (RPi) | ~12 ms per window |
| AE Anomaly Detection Rate | 98.3% |
| AE False Alarm Rate | 5.0% |
| AE Inference Time (RPi) | ~3 ms per sample |

---

## Datasets Reference

- **CWRU Bearing Dataset** — https://engineering.case.edu/bearingdatacenter
- **NASA IMS Bearing Dataset** — https://www.nasa.gov/intelligent-systems-division
- **Kaggle Railway Track** — https://www.kaggle.com/datasets/salmaneunus/railway-track-fault-detection

---

## Notes

- Models are exported with `SELECT_TF_OPS` flag enabled to support all CWRU dataset operations
- On RPi, NumPy must be `1.26.4` or older (NumPy 2.x breaks `tflite_runtime`)
- Use `tf.lite.Interpreter` directly instead of `tflite_runtime` to avoid `_ARRAY_API` errors

---

## License

Educational / Academic use only. Trained on publicly available CWRU dataset.
