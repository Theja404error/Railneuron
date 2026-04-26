import sqlite3
import os
import sys
sys.path.append('/home/bimbo/railneuron')
from config import DB_PATH

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            accel_x     REAL,
            accel_y     REAL,
            accel_z     REAL,
            magnitude   REAL,
            temperature REAL,
            ambient     REAL,
            distance    REAL,
            weight      REAL,
            latitude    REAL,
            longitude   REAL,
            speed       REAL,
            health_score INTEGER,
            status      TEXT
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            alert_type  TEXT    NOT NULL,
            severity    TEXT    NOT NULL,
            message     TEXT,
            latitude    REAL,
            longitude   REAL
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS maintenance_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            event_type  TEXT    NOT NULL,
            description TEXT,
            rul_days    INTEGER
        )
    ''')

    conn.commit()
    conn.close()
    print(f"[DataLogger] Database initialised at {DB_PATH} ✓")


def log_reading(data, health_score, status):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO sensor_readings (
            timestamp, accel_x, accel_y, accel_z, magnitude,
            temperature, ambient, distance, weight,
            latitude, longitude, speed, health_score, status
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    ''', (
        data["timestamp"],
        data["accel_x"],   data["accel_y"],  data["accel_z"],
        data["magnitude"], data["temperature"], data["ambient"],
        data["distance"],  data["weight"],
        data["latitude"],  data["longitude"], data["speed"],
        health_score, status
    ))
    conn.commit()
    conn.close()


def log_alert(alert_type, severity, message, lat=0.0, lon=0.0):
    from datetime import datetime
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO alerts (timestamp, alert_type, severity, message, latitude, longitude)
        VALUES (?,?,?,?,?,?)
    ''', (datetime.now().isoformat(), alert_type, severity, message, lat, lon))
    conn.commit()
    conn.close()
    print(f"[DataLogger] ALERT logged — [{severity}] {alert_type}: {message}")


def log_maintenance(event_type, description, rul_days=None):
    from datetime import datetime
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO maintenance_log (timestamp, event_type, description, rul_days)
        VALUES (?,?,?,?)
    ''', (datetime.now().isoformat(), event_type, description, rul_days))
    conn.commit()
    conn.close()


def get_recent_readings(limit=50):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT * FROM sensor_readings
        ORDER BY id DESC LIMIT ?
    ''', (limit,))
    rows = c.fetchall()
    conn.close()
    return rows


def get_recent_alerts(limit=20):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT * FROM alerts
        ORDER BY id DESC LIMIT ?
    ''', (limit,))
    rows = c.fetchall()
    conn.close()
    return rows


if __name__ == "__main__":
    init_db()

    # Test insert
    test_data = {
        "timestamp": "2025-01-01T00:00:00",
        "accel_x": 0.1, "accel_y": 0.2, "accel_z": 9.8,
        "magnitude": 9.8, "temperature": 35.0, "ambient": 28.0,
        "distance": 150.0, "weight": 12.5,
        "latitude": 13.0827, "longitude": 80.2707, "speed": 0.0
    }
    log_reading(test_data, health_score=92, status="SAFE")
    log_alert("VIBRATION", "WARNING", "High vibration detected", 13.0827, 80.2707)
    print("[DataLogger] Test entries written ✓")

    rows = get_recent_readings(5)
    print(f"[DataLogger] Recent readings: {len(rows)} found")

    alerts = get_recent_alerts(5)
    print(f"[DataLogger] Recent alerts: {len(alerts)} found")
