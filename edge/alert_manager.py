import sys
sys.path.append('/home/bimbo/railneuron')
from config import *
from edge.data_logger import log_alert

class AlertManager:
    def __init__(self):
        self.last_alerts = {}

    def compute_health_score(self, data):
        score = 100

        # Vibration penalty
        mag = data["magnitude"]
        if mag > VIBRATION_THRESHOLD:
            score -= 40
        elif mag > 1.5:
            score -= 15

        # Temperature penalty
        temp = data["temperature"]
        if temp > TEMP_THRESHOLD_HIGH or temp < TEMP_THRESHOLD_LOW:
            score -= 30
        elif temp > 50 or temp < 0:
            score -= 10

        # Obstacle penalty
        dist = data["distance"]
        if dist < DISTANCE_THRESHOLD:
            score -= 25
        elif dist < 60:
            score -= 10

        # Weight penalty
        weight = data["weight"]
        if weight > LOAD_THRESHOLD:
            score -= 20
        elif weight > LOAD_THRESHOLD * 0.8:
            score -= 8

        return max(0, min(100, score))

    def get_status(self, score):
        if score >= HEALTH_SAFE:
            return "SAFE"
        elif score >= HEALTH_WARNING:
            return "WARNING"
        else:
            return "DANGER"

    def check_alerts(self, data, score):
        alerts = []
        status = self.get_status(score)

        # Vibration alert
        if data["magnitude"] > VIBRATION_THRESHOLD:
            alert = {
                "type":     "VIBRATION",
                "severity": "DANGER",
                "message":  f"High vibration {data['magnitude']:.2f}g detected"
            }
            alerts.append(alert)

        # Temperature alert
        if data["temperature"] > TEMP_THRESHOLD_HIGH:
            alert = {
                "type":     "THERMAL",
                "severity": "DANGER",
                "message":  f"Rail overheating {data['temperature']:.1f}C"
            }
            alerts.append(alert)

        elif data["temperature"] < TEMP_THRESHOLD_LOW:
            alert = {
                "type":     "THERMAL",
                "severity": "WARNING",
                "message":  f"Rail too cold {data['temperature']:.1f}C"
            }
            alerts.append(alert)

        # Obstacle alert
        if data["distance"] < DISTANCE_THRESHOLD:
            alert = {
                "type":     "OBSTACLE",
                "severity": "DANGER",
                "message":  f"Obstacle at {data['distance']}cm"
            }
            alerts.append(alert)

        # Overload alert
        if data["weight"] > LOAD_THRESHOLD:
            alert = {
                "type":     "OVERLOAD",
                "severity": "WARNING",
                "message":  f"Load {data['weight']:.1f}kg exceeds limit"
            }
            alerts.append(alert)

        # Log new alerts (avoid duplicate spam)
        for a in alerts:
            key = a["type"]
            if self.last_alerts.get(key) != a["severity"]:
                log_alert(
                    a["type"], a["severity"], a["message"],
                    data.get("latitude", 0),
                    data.get("longitude", 0)
                )
                self.last_alerts[key] = a["severity"]
                print(f"[AlertManager] {a['severity']} — {a['message']}")

        # Clear resolved alerts
        if data["magnitude"] <= VIBRATION_THRESHOLD:
            self.last_alerts.pop("VIBRATION", None)
        if TEMP_THRESHOLD_LOW <= data["temperature"] <= TEMP_THRESHOLD_HIGH:
            self.last_alerts.pop("THERMAL", None)
        if data["distance"] >= DISTANCE_THRESHOLD:
            self.last_alerts.pop("OBSTACLE", None)
        if data["weight"] <= LOAD_THRESHOLD:
            self.last_alerts.pop("OVERLOAD", None)

        return alerts, status


if __name__ == "__main__":
    am = AlertManager()

    # Test normal
    test_normal = {
        "magnitude": 0.5, "temperature": 35.0,
        "distance": 150.0, "weight": 50.0,
        "latitude": 13.08, "longitude": 80.27
    }
    score = am.compute_health_score(test_normal)
    status = am.get_status(score)
    print(f"Normal  — Score: {score}  Status: {status}")

    # Test danger
    test_danger = {
        "magnitude": 3.5, "temperature": 75.0,
        "distance": 15.0, "weight": 600.0,
        "latitude": 13.08, "longitude": 80.27
    }
    score = am.compute_health_score(test_danger)
    status = am.get_status(score)
    alerts, _ = am.check_alerts(test_danger, score)
    print(f"Danger  — Score: {score}  Status: {status}")
    print(f"Alerts fired: {len(alerts)}")
