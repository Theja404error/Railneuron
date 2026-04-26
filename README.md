# RailNeuron

**IoT-Enabled Neural Edge Computing Framework for Real-Time Railway Defect Classification and Predictive Maintenance**

A complete edge-AI system running on Raspberry Pi 4B that performs real-time railway track monitoring using deep learning models, multi-sensor fusion, and on-device inference — at under ₹50,000/node deployment cost.

---

## Project Overview

RailNeuron addresses the critical need for affordable, intelligent railway infrastructure monitoring. Traditional SCADA systems cost ₹5L+ per node; this project demonstrates equivalent capability at less than 10% of that cost using neural edge computing.

**Aligned with:** SDG 9 (Industry, Innovation & Infrastructure) and India's National Mission for Smart Cities.

---

## Features

### AI/ML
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
