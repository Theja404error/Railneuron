import threading
import time
import queue
import subprocess
import sys

sys.path.append('/home/bimbo/railneuron')
from edge.settings_manager import get_settings

class VoiceAlertManager:
    def __init__(self):
        self.queue       = queue.Queue()
        self.last_alerts = {}
        self.cooldown    = 30
        self.running     = False
        self.settings    = get_settings()
        print("[Voice] Alert manager initialised ✓")

    def _speak(self, text):
        try:
            subprocess.run([
                "espeak-ng",
                "-s", "140", "-a", "200", "-p", "40",
                "-v", "en-us+f3", text
            ], timeout=30, capture_output=True)
            print(f"[Voice] Spoke: {text[:60]}")
        except Exception as e:
            print(f"[Voice] Speak error: {e}")

    def _speak_loop(self):
        while self.running:
            try:
                msg = self.queue.get(timeout=1)
                if self.settings.get("voice_enabled"):
                    self._speak(msg)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Voice] Loop error: {e}")

    def _can_speak(self, alert_type):
        now  = time.time()
        last = self.last_alerts.get(alert_type, 0)
        if now - last > self.cooldown:
            self.last_alerts[alert_type] = now
            return True
        return False

    def check_and_speak(self, data):
        if not self.settings.get("voice_enabled"):
            return

        status = data.get("status", "SAFE")
        obs    = data.get("obstacle_count", 0)
        vc     = data.get("vibration_class", "NORMAL")
        score  = data.get("health_score", 100)
        temp   = data.get("temperature", 0)

        if status == "DANGER" and self._can_speak("DANGER"):
            parts = ["Warning! Danger detected on railway track."]
            if obs > 0: parts.append(f"{obs} obstacles detected.")
            if vc == "MAJOR_CRACK":
                parts.append("Major crack detected.")
            elif vc in ["BALL_FAULT","INNER_RACE","OUTER_RACE"]:
                parts.append("Bearing fault detected.")
            if temp > 60:
                parts.append("Temperature anomaly.")
            parts.append(f"Health score {score} percent.")
            self.queue.put(" ".join(parts))

        elif status == "WARNING" and self._can_speak("WARNING"):
            self.queue.put(
                f"Caution. Warning on track. "
                f"Health score {score} percent."
            )

        if data.get("thermal_anomaly") and self._can_speak("THERMAL"):
            self.queue.put(
                f"Thermal anomaly. Temperature {temp:.0f} Celsius."
            )

    def start(self):
        self.running = True
        threading.Thread(target=self._speak_loop, daemon=True).start()
        if self.settings.get("voice_enabled"):
            self.queue.put(
                "Rail Neuron system online. All sensors active."
            )
        print("[Voice] Started ✓")

    def stop(self):
        self.running = False
        print("[Voice] Stopped.")
