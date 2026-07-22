# RailNeuron — How to Use

---

## 1. Connections

| Sensor | Interface | Address / Pins | Notes |
|---|---|---|---|
| ADXL345 (accelerometer) | I2C | `0x53` | Vibration sensing |
| MLX90614 (IR thermometer) | I2C | `0x5A` | Non-contact thermal sensing |
| SSD1306/SH1106 (OLED) | I2C | `0x3C` | Local health/status display |
| HC-SR04 (ultrasonic) | GPIO | Trig/Echo pins (see `config.py`) | Obstacle/clearance detection |
| HX711 + Load Cell | GPIO | DT/SCK pins (see `config.py`) | Strain/weight sensing |
| NEO-6M (GPS) | UART | GPIO 14 (TX) / 15 (RX) | Geolocation |
| Pi Camera V2 | CSI | Camera ribbon port | Visual crack/obstacle detection |
| Status LEDs (G/Y/R) + Buzzer | GPIO | See `config.py` for exact pin numbers | Local alert indicators |

Exact GPIO pin numbers are defined in `config.py` at the repo root — check that file for the authoritative pin mapping before wiring.

**Verifying I2C devices are detected:**
```bash
sudo i2cdetect -y 1
```
You should see `53` (ADXL345), `5a` (MLX90614), and `3c` (OLED) listed in the address grid.

---

## 2. Starting and Stopping the Project

### As a Service (recommended — auto-starts on boot)

**Start:**
```bash
sudo systemctl start railneuron.service
```

**Stop:**
```bash
sudo systemctl stop railneuron.service
```

**Restart** (after any code change):
```bash
sudo systemctl restart railneuron.service
```

**Check status:**
```bash
sudo systemctl status railneuron.service
```
Press `q` to exit the status view.

**View live logs:**
```bash
journalctl -u railneuron.service -f
```
Press `Ctrl+C` to stop following.

**View recent logs (last 50 lines, non-live):**
```bash
journalctl -u railneuron.service -n 50 --no-pager
```

**Enable/disable auto-start on boot:**
```bash
sudo systemctl enable railneuron.service   # auto-start ON
sudo systemctl disable railneuron.service  # auto-start OFF
```

### Manual Run (for debugging, not for normal operation)

Stop the service first to avoid port conflicts, then:
```bash
sudo systemctl stop railneuron.service
cd /home/bimbo/railneuron
source venv/bin/activate
python main.py
```
Press `Ctrl+C` to stop. Remember to restart the service afterward:
```bash
sudo systemctl start railneuron.service
```

### Accessing the Dashboard

Once running, the dashboard is available at:
```
http://192.168.137.182:5000
```
(or the Pi's current IP / Tailscale address if different).

---

## 3. Viewing and Editing Code on the RPi via RealVNC

### Connecting

1. Open **RealVNC Viewer** on your laptop.
2. Enter the Pi's IP address (e.g. `192.168.137.182`) or Tailscale address.
3. Log in with the Pi's username/password (`bimbo` / your set password).

### Opening a Terminal

Click the **terminal icon** in the taskbar, or right-click the desktop → **Open Terminal**.

### Viewing Code Files

**View an entire file with line numbers:**
```bash
cat -n /home/bimbo/railneuron/main.py
```

**View just a specific range of lines** (e.g. lines 230–270):
```bash
sed -n '230,270p' /home/bimbo/railneuron/main.py
```

**Search for a specific term across the codebase:**
```bash
grep -rn "run_all" /home/bimbo/railneuron/
```

### Editing Code Files

Use `nano` (simple, built-in terminal editor):
```bash
nano /home/bimbo/railneuron/main.py
```

- Navigate with arrow keys.
- **Save:** `Ctrl+O`, then `Enter` to confirm the filename.
- **Exit:** `Ctrl+X`.
- **Search within file:** `Ctrl+W`, type search term, `Enter`.

After editing any file the service depends on, always restart it:
```bash
sudo systemctl restart railneuron.service
```

### Transferring Files Between Laptop and Pi

**From laptop to Pi** (e.g. pushing an updated model file):
```powershell
scp path\to\local\file.tflite bimbo@192.168.137.182:/home/bimbo/railneuron/models/
```

**From Pi to laptop** (e.g. pulling current code for a GitHub commit):
```powershell
scp bimbo@192.168.137.182:/home/bimbo/railneuron/main.py .\main.py
```

Run `scp` commands from your **laptop's** terminal (PowerShell/CMD), not from inside the Pi's VNC session.