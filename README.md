# RailNeuron

**IoT-Enabled Neural Edge Computing Framework for Real-Time Railway Defect Classification and Predictive Maintenance**

A complete edge-AI system running on Raspberry Pi 4B that performs real-time railway track monitoring using deep learning models, multi-sensor fusion, and on-device inference — at under ₹50,000/node deployment cost.

---

## Project Overview

RailNeuron addresses the critical need for affordable, intelligent railway infrastructure monitoring. Traditional SCADA systems cost ₹5L+ per node; this project demonstrates equivalent capability at less than 10% of that cost using neural edge computing.

**Aligned with:** SDG 9 (Industry, Innovation & Infrastructure) and India's National Mission for Smart Cities.

---

## Features

### AI / ML

- **1D-CNN Vibration Classifier** — 98.47% accuracy on CWRU bearing fault dataset
- **Autoencoder Anomaly Detector** — 98.3% fault detection, 5% false alarm
- **YOLOv5-nano Obstacle Detection** — Real-time camera-based detection
- **Online Learning** — Continuously retrains on new sensor data
- **RUL (Remaining Useful Life) Estimation** — Predictive maintenance

### Sensors

- ADXL345 — Vibration (I2C)
- MLX90614 — Non-contact rail temperature (I2C)
- HC-SR04 — Obstacle distance (Ultrasonic)
- HX711 + Load Cell — Track load monitoring
- NEO-6M — GPS location tracking
- Pi Camera V2 — Visual obstacle detection
- SH1106 OLED 1.3" — Local display

### Dashboard

- Real-time Flask + Socket.IO web dashboard
- Live charts (Chart.js): vibration + temperature
- GPS map with movement trail (Leaflet)
- Camera live feed with obstacle bounding boxes
- Train speed gauge with max tracking
- Defect counter (6 categories)
- System uptime + dark/light theme
- QR code for mobile access
- CSV data export

### Alerts

- 📧 Email alerts (Gmail SMTP)
- 📱 SMS alerts (Fast2SMS)
- 🔊 Voice alerts (espeak-ng)
- 📄 Auto hourly PDF reports
- 🎛️ Dashboard settings panel — toggle alerts + change recipients

---

## Hardware Setup

| Component | Connection | RPi Pin |
|---|---|---|
| ADXL345 (VCC, GND, SDA, SCL) | I2C | 1, 6, 3, 5 |
| MLX90614 (VCC, GND, SDA, SCL) | I2C | 1, 6, 3, 5 |
| OLED SH1106 (VCC, GND, SDA, SCK) | I2C | 1, 6, 3, 5 |
| HC-SR04 TRIG | GPIO23 | Pin 16 |
| HC-SR04 ECHO (via 10kΩ) | GPIO24 | Pin 18 |
| HX711 DT, SCK | GPIO5, 6 | Pin 29, 31 |
| NEO-6M TX, RX | UART | Pin 10, 8 |
| Pi Camera | CSI | — |
| LEDs (G/Y/R), Buzzer | GPIO 17, 27, 22, 18 | — |

---

## Software Stack

- **Python 3.11** (Raspberry Pi OS Bookworm)
- **TensorFlow Lite** — On-device inference
- **OpenCV** — Camera processing
- **Flask + Socket.IO** — Real-time dashboard
- **SQLite** — Local data storage
- **luma.oled** — OLED display driver
- **espeak-ng** — Text-to-speech
- **reportlab** — PDF generation

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Theja404error/Railneuron.git
cd Railneuron
```

### 2. Set up virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install numpy pandas flask flask-socketio opencv-python-headless \
            adafruit-circuitpython-adxl34x adafruit-circuitpython-mlx90614 \
            RPi.GPIO gpiozero pyserial pynmea2 sqlalchemy tensorflow \
            luma.oled pillow reportlab qrcode requests

sudo apt install -y libcamera-apps espeak-ng
```

### 4. Configure credentials

Edit `edge/email_alerts.py`, `edge/sms_alerts.py`, `edge/report_generator.py` and replace placeholders with your own credentials:

- `EMAIL_SENDER` — your Gmail
- `EMAIL_PASSWORD` — Gmail App Password (16-digit)
- `FAST2SMS_API_KEY` — your Fast2SMS API key
- `SMS_PHONE` — recipient phone number

### 5. Enable interfaces

```bash
sudo raspi-config
# Enable: I2C, SPI, Serial Hardware (disable serial console), Camera
```

### 6. Run the project

```bash
python3 main.py
```

Dashboard at: `http://<rpi-ip>:5000`

For service-based auto-start, see [RUN.md](RUN.md).

---

## Documentation

- [VIEW.md](VIEW.md) — Commands to view all source files
- [RUN.md](RUN.md) — Service control + manual run + troubleshooting

---

## Project Structure

railneuron/
├── config.py                    # GPIO + threshold config
├── main.py                      # Main orchestrator
├── README.md                    # This file
├── VIEW.md                      # File viewing commands
├── RUN.md                       # Run & service commands
├── .gitignore
├── sensors/
│   ├── sensor_manager.py        # All sensor reading
│   ├── camera_manager.py        # Pi Camera + obstacle detection
│   └── *_test.py                # Individual sensor tests
├── edge/
│   ├── inference_engine.py      # CNN + Autoencoder inference
│   ├── alert_manager.py         # Health score + thresholds
│   ├── data_logger.py           # SQLite logging
│   ├── display_manager.py       # OLED display
│   ├── email_alerts.py          # Gmail SMTP alerts
│   ├── sms_alerts.py            # Fast2SMS alerts
│   ├── voice_alerts.py          # espeak-ng TTS
│   ├── report_generator.py      # PDF report + email
│   ├── online_learner.py        # Online model retraining
│   └── settings_manager.py      # User preferences
├── dashboard/
│   ├── app.py                   # Flask + Socket.IO server
│   └── templates/
│       └── index.html           # Web dashboard UI
├── models/
│   ├── vibration_cnn.tflite     # 1D-CNN model (71.5 KB)
│   ├── autoencoder.tflite       # Autoencoder (11.4 KB)
│   ├── cnn_classes.npy
│   ├── ae_threshold.npy
│   ├── ae_scaler_min.npy
│   └── ae_scaler_scale.npy
└── data/
└── (runtime data — DB, frames, settings — git-ignored)


---

## Datasets Used (for training)

- **CWRU Bearing Dataset** — Vibration fault classification
- **NASA IMS Bearing Dataset** — RUL estimation
- **Kaggle Railway Track** — Visual defect samples
- **UAV-RSOD** — Obstacle detection training
- **FEMTO Bearing** — Bearing degradation
- **FaultSeg** — Crack segmentation

---

## Auto-start on Boot

The project includes a systemd service. Once installed, RailNeuron starts automatically on every RPi boot.

```bash
sudo systemctl enable railneuron
sudo systemctl start railneuron
```

See [RUN.md](RUN.md) for full service control commands.

---

## Team

| Member | Role |
|---|---|
| Akshay | Lead Developer, AI/ML |
| Thejaswini M | Hardware Integration |
| Prapulla M Harthi | Dashboard / Frontend |
| Tejaswini M | Sensor Calibration |
| Sai Vaishnavi BN | Documentation / Testing |

**Faculty Guide:** Dr. Poornima G  
**Department:** Electronics & Communication Engineering  
**Institution:** Sri Venkateshwara College of Engineering, Bengaluru  
**Academic Year:** 2025-26

---

## License

Academic project — for educational purposes.
