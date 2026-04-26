import smtplib
import threading
import time
import sys
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

sys.path.append('/home/bimbo/railneuron')
from edge.settings_manager import get_settings

EMAIL_SENDER   = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"

class EmailAlertManager:
    def __init__(self):
        self.last_alert_time = {}
        self.cooldown        = 60
        self.settings        = get_settings()
        print("[Email] Alert manager initialised ✓")

    def _get_recipient(self):
        return self.settings.get("email_recipient") or \
               "recipient@gmail.com"

    def _send(self, subject, body):
        try:
            recipient = self._get_recipient()
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"]    = EMAIL_SENDER
            msg["To"]      = recipient

            html = f"""
            <html><body style="font-family:Arial;background:#0d1117;
                               color:#e6edf3;padding:20px">
              <div style="max-width:600px;margin:auto;
                          background:#161b22;border-radius:10px;
                          padding:24px;border:1px solid #30363d">
                <h2 style="color:#1D9E75;margin:0 0 16px">RailNeuron Alert</h2>
                <div style="background:#21262d;border-radius:8px;
                            padding:16px;margin-bottom:16px">
                  {body.replace(chr(10), '<br>')}
                </div>
                <p style="color:#8b949e;font-size:12px;margin:0">
                  RailNeuron IoT —
                  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                </p>
              </div>
            </body></html>
            """

            msg.attach(MIMEText(body, "plain"))
            msg.attach(MIMEText(html,  "html"))

            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(EMAIL_SENDER, EMAIL_PASSWORD)
                server.sendmail(EMAIL_SENDER, recipient, msg.as_string())
            print(f"[Email] Sent to {recipient}: {subject}")
            return True

        except Exception as e:
            print(f"[Email] Failed: {e}")
            return False

    def _can_send(self, alert_type):
        now  = time.time()
        last = self.last_alert_time.get(alert_type, 0)
        if now - last > self.cooldown:
            self.last_alert_time[alert_type] = now
            return True
        return False

    def check_and_send(self, data):
        if not self.settings.get("email_enabled"):
            return

        status = data.get("status", "SAFE")
        score  = data.get("health_score", 100)
        vib    = data.get("magnitude", 0.0)
        temp   = data.get("temperature", 0.0)
        vc     = data.get("vibration_class", "NORMAL")
        rul    = data.get("rul_days", 365)
        obs    = data.get("obstacle_count", 0)
        lat    = data.get("latitude", 0.0)
        lon    = data.get("longitude", 0.0)
        ts     = data.get("timestamp", "")

        if status == "DANGER" and self._can_send("DANGER"):
            subject = "🚨 RailNeuron DANGER ALERT!"
            body = f"""
DANGER DETECTED on Railway Track!

Time       : {ts}
Status     : {status}
Health     : {score}%

Sensor Readings:
  Vibration  : {vib:.2f}g ({vc})
  Temperature: {temp:.1f}°C
  Obstacles  : {obs}
  RUL        : {rul} days

Location: {lat:.4f}, {lon:.4f}
Maps: https://maps.google.com/?q={lat},{lon}

Immediate inspection required!
            """
            threading.Thread(
                target=self._send, args=(subject, body), daemon=True
            ).start()

        elif status == "WARNING" and self._can_send("WARNING"):
            subject = "⚠️ RailNeuron WARNING"
            body = f"""
WARNING on Railway Track!

Time  : {ts}
Status: {status}
Health: {score}%

Vibration  : {vib:.2f}g ({vc})
Temperature: {temp:.1f}°C
RUL        : {rul} days

Location: {lat:.4f}, {lon:.4f}
            """
            threading.Thread(
                target=self._send, args=(subject, body), daemon=True
            ).start()

        if rul <= 7 and self._can_send("RUL_CRITICAL"):
            subject = "🔧 RailNeuron — Critical Maintenance"
            body = f"""
CRITICAL maintenance needed!

RUL    : {rul} days
Vib    : {vc}
Health : {score}%

Location: {lat:.4f}, {lon:.4f}
            """
            threading.Thread(
                target=self._send, args=(subject, body), daemon=True
            ).start()

        if data.get("thermal_anomaly") and self._can_send("THERMAL"):
            subject = "🌡️ RailNeuron — Thermal Anomaly"
            body = f"""
THERMAL ANOMALY!

Temperature: {temp:.1f}°C
Health     : {score}%
Time       : {ts}

Location: {lat:.4f}, {lon:.4f}
            """
            threading.Thread(
                target=self._send, args=(subject, body), daemon=True
            ).start()


if __name__ == "__main__":
    em = EmailAlertManager()
    em._send(
        "✅ RailNeuron Test",
        f"Test email from RailNeuron.\n"
        f"Time: {datetime.now().strftime('%H:%M:%S')}"
    )
