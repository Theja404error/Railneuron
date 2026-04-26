# RailNeuron — Run & Service Control

## Auto-Start Service Management

### Check status

```bash
sudo systemctl status railneuron
```

### Stop auto-running service

```bash
sudo systemctl stop railneuron
```

### Start service manually

```bash
sudo systemctl start railneuron
```

### Restart service

```bash
sudo systemctl restart railneuron
```

### Disable auto-start on boot

```bash
sudo systemctl disable railneuron
```

### Enable auto-start on boot

```bash
sudo systemctl enable railneuron
```

### View live logs

```bash
sudo journalctl -u railneuron -f
```

Press **Ctrl+C** to exit.

### View last 50 log lines

```bash
sudo journalctl -u railneuron -n 50
```

---

## Manual Run (for development / debugging)

### Step 1 — Stop the auto-service first

```bash
sudo systemctl stop railneuron
```

### Step 2 — Free port 5000 if stuck

```bash
sudo fuser -k 5000/tcp
```

### Step 3 — Activate virtual environment

```bash
cd ~/railneuron
source venv/bin/activate
```

### Step 4 — Run the project

```bash
python3 main.py
```

### Step 5 — Open dashboard

On your laptop browser:
http://192.168.137.182:5000

(Replace `192.168.137.182` with your RPi IP — find it via `hostname -I`)

### Step 6 — Stop manual run

Press **Ctrl+C** in the terminal.

---

## Resume Auto-Start After Manual Testing

```bash
sudo systemctl start railneuron
```

---

## Individual Module Tests

```bash
cd ~/railneuron
source venv/bin/activate

# Test each sensor
python3 sensors/adxl345_test.py
python3 sensors/mlx90614_test.py
python3 sensors/camera_test.py

# Test alerts
python3 edge/email_alerts.py
python3 edge/sms_alerts.py
python3 edge/voice_alerts.py

# Test report generation
python3 edge/report_generator.py

# Test settings
python3 edge/settings_manager.py
```

---

## Reboot RPi

```bash
sudo reboot
```

After reboot, RailNeuron auto-starts in ~30 seconds.

---

## Shutdown RPi

```bash
sudo shutdown -h now
```

---

## Find RPi IP Address

```bash
hostname -I
```

---

## Common Troubleshooting

### Port 5000 already in use

```bash
sudo fuser -k 5000/tcp
```

### Service won't start — check logs

```bash
sudo journalctl -u railneuron -n 100
```

### Sensors not detected

```bash
sudo i2cdetect -y 1
```

Should show: `0x3c` (OLED), `0x53` (ADXL345), `0x5a` (MLX90614)

### Reset everything

```bash
sudo systemctl restart railneuron
```

