# RailNeuron — File Viewer Commands

Quick commands to view all source files in the project.

## Configuration

```bash
cat ~/railneuron/config.py
cat ~/railneuron/.gitignore
cat ~/railneuron/README.md
```

## Main Entry Point

```bash
cat ~/railneuron/main.py
```

## Sensors

```bash
cat ~/railneuron/sensors/sensor_manager.py
cat ~/railneuron/sensors/camera_manager.py
cat ~/railneuron/sensors/adxl345_test.py
cat ~/railneuron/sensors/mlx90614_test.py
cat ~/railneuron/sensors/hcsr04_test.py
cat ~/railneuron/sensors/hx711_test.py
cat ~/railneuron/sensors/hx711_test2.py
cat ~/railneuron/sensors/gps_test.py
cat ~/railneuron/sensors/camera_test.py
```

## Edge AI / Logic

```bash
cat ~/railneuron/edge/inference_engine.py
cat ~/railneuron/edge/alert_manager.py
cat ~/railneuron/edge/data_logger.py
cat ~/railneuron/edge/display_manager.py
cat ~/railneuron/edge/email_alerts.py
cat ~/railneuron/edge/sms_alerts.py
cat ~/railneuron/edge/voice_alerts.py
cat ~/railneuron/edge/report_generator.py
cat ~/railneuron/edge/online_learner.py
cat ~/railneuron/edge/settings_manager.py
```

## Dashboard

```bash
cat ~/railneuron/dashboard/app.py
cat ~/railneuron/dashboard/templates/index.html
```

## Models (binary — list only)

```bash
ls -lh ~/railneuron/models/
```

## Database

```bash
sqlite3 ~/railneuron/data/railneuron.db ".tables"
sqlite3 ~/railneuron/data/railneuron.db "SELECT * FROM readings LIMIT 5;"
sqlite3 ~/railneuron/data/railneuron.db "SELECT * FROM alerts LIMIT 5;"
```

## Settings

```bash
cat ~/railneuron/data/settings.json
```

## Service File

```bash
cat /etc/systemd/system/railneuron.service
```

## View All Python Files at Once

```bash
find ~/railneuron -name "*.py" -not -path "*/venv/*" -exec echo "=== {} ===" \; -exec cat {} \;
```

## File Tree

```bash
tree ~/railneuron -I 'venv|__pycache__|*.pyc'
