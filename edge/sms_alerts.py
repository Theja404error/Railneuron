import requests
import threading
import time
import sys

sys.path.append('/home/bimbo/railneuron')
from edge.settings_manager import get_settings

FAST2SMS_API_KEY = "your_fast2sms_api_key"

class SMSAlertManager:
    def __init__(self):
        self.last_alerts = {}
        self.cooldown    = 300
        self.settings    = get_settings()
        print("[SMS] Alert manager initialised ✓")

    def _get_phone(self):
        return self.settings.get("sms_phone") or "your_phone_number"

    def _send(self, message):
        try:
            phone = self._get_phone()
            url   = "https://www.fast2sms.com/dev/bulkV2"
            payload = {
                "authorization": FAST2SMS_API_KEY,
                "route":         "q",
                "message":       message,
                "numbers":       phone,
                "flash":         0
            }
            headers = {"cache-control": "no-cache"}
            r = requests.get(
                url, params=payload, headers=headers, timeout=10
            )
            result = r.json()
            if result.get("return"):
                print(f"[SMS] Sent to {phone}")
                return True
            else:
                print(f"[SMS] Failed: {result}")
                return False
        except Exception as e:
            print(f"[SMS] Error: {e}")
            return False

    def _can_send(self, alert_type):
        now  = time.time()
        last = self.last_alerts.get(alert_type, 0)
        if now - last > self.cooldown:
            self.last_alerts[alert_type] = now
            return True
        return False

    def check_and_send(self, data):
        if not self.settings.get("sms_enabled"):
            return

        status = data.get("status", "SAFE")
        score  = data.get("health_score", 100)
        vc     = data.get("vibration_class", "NORMAL")
        obs    = data.get("obstacle_count", 0)
        rul    = data.get("rul_days", 365)
        lat    = data.get("latitude", 0)
        lon    = data.get("longitude", 0)

        if status == "DANGER" and self._can_send("DANGER"):
            msg = (
                f"RailNeuron DANGER! "
                f"Score:{score}% Vib:{vc} "
                f"Obs:{obs} Loc:{lat:.3f},{lon:.3f}. "
                f"Action required!"
            )[:160]
            threading.Thread(
                target=self._send, args=(msg,), daemon=True
            ).start()

        elif status == "WARNING" and self._can_send("WARNING"):
            msg = (
                f"RailNeuron WARNING. Score:{score}% "
                f"Vib:{vc}. Check track."
            )[:160]
            threading.Thread(
                target=self._send, args=(msg,), daemon=True
            ).start()

        if rul <= 7 and self._can_send("RUL"):
            msg = (
                f"RailNeuron: RUL {rul} days. "
                f"Maintenance urgent."
            )[:160]
            threading.Thread(
                target=self._send, args=(msg,), daemon=True
            ).start()


if __name__ == "__main__":
    sm = SMSAlertManager()
    print("Test SMS...")
    print("Result:", sm._send("RailNeuron test SMS"))
