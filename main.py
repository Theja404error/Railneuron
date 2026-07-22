import time
import threading
import sys
sys.path.append('/home/bimbo/railneuron')

from config import *
from edge.data_logger      import init_db, log_reading, log_maintenance, get_recent_alerts
from edge.alert_manager    import AlertManager
from edge.inference_engine import InferenceEngine

try:
    from sensors.sensor_manager import SensorManager
    HARDWARE_AVAILABLE = True
except Exception as e:
    print(f"[Main] Hardware import failed: {e}")
    HARDWARE_AVAILABLE = False

try:
    from sensors.camera_manager import CameraManager
    CAMERA_AVAILABLE = True
except Exception as e:
    print(f"[Main] Camera import failed: {e}")
    CAMERA_AVAILABLE = False

try:
    from edge.display_manager import DisplayManager
    DISPLAY_AVAILABLE = True
except Exception as e:
    print(f"[Main] Display import failed: {e}")
    DISPLAY_AVAILABLE = False

try:
    from edge.email_alerts import EmailAlertManager
    EMAIL_AVAILABLE = True
except Exception as e:
    print(f"[Main] Email import failed: {e}")
    EMAIL_AVAILABLE = False

try:
    from edge.report_generator import ReportGenerator
    REPORT_AVAILABLE = True
except Exception as e:
    print(f"[Main] Report import failed: {e}")
    REPORT_AVAILABLE = False

try:
    from edge.online_learner import OnlineLearner
    LEARNER_AVAILABLE = True
except Exception as e:
    print(f"[Main] Learner import failed: {e}")
    LEARNER_AVAILABLE = False

try:
    from edge.voice_alerts import VoiceAlertManager
    VOICE_AVAILABLE = True
except Exception as e:
    print(f"[Main] Voice import failed: {e}")
    VOICE_AVAILABLE = False

try:
    from edge.sms_alerts import SMSAlertManager
    SMS_AVAILABLE = True
except Exception as e:
    print(f"[Main] SMS import failed: {e}")
    SMS_AVAILABLE = False

import dashboard.app as dashboard_module
from dashboard.app import app, socketio


class RailNeuron:
    def __init__(self):
        print("\n" + "="*50)
        print("   RailNeuron — Starting up...")
        print("="*50 + "\n")

        init_db()
        self.alert_mgr     = AlertManager()
        self.inference     = InferenceEngine()
        self.mag_history   = []
        self.running       = False
        self.app           = app
        self.socketio      = socketio
        self.dashboard_mod = dashboard_module

        self.defect_counts = {
            "MAJOR_CRACK":0,"MICRO_CRACK":0,
            "BALL_FAULT":0,"INNER_RACE":0,
            "OUTER_RACE":0,"THERMAL":0
        }
        self.last_report_time = time.time()

        try:
            if HARDWARE_AVAILABLE:
                self.sensors = SensorManager()
                print("[Main] Sensors connected ✓")
            else:
                self.sensors = None
        except Exception as e:
            print(f"[Main] Sensors failed: {e}")
            self.sensors = None

        try:
            if CAMERA_AVAILABLE:
                self.camera = CameraManager()
                self.camera.start()
                print("[Main] Camera started ✓")
            else:
                self.camera = None
        except Exception as e:
            print(f"[Main] Camera failed: {e}")
            self.camera = None

        try:
            if DISPLAY_AVAILABLE:
                self.display = DisplayManager()
                self.display.start()
                print("[Main] OLED started ✓")
            else:
                self.display = None
        except Exception as e:
            print(f"[Main] Display failed: {e}")
            self.display = None

        try:
            if EMAIL_AVAILABLE:
                self.email = EmailAlertManager()
                self.dashboard_mod.email_mgr = self.email
                print("[Main] Email ready ✓")
            else:
                self.email = None
        except Exception as e:
            print(f"[Main] Email failed: {e}")
            self.email = None

        try:
            if REPORT_AVAILABLE:
                self.report = ReportGenerator()
                self.dashboard_mod.report_generator = self.report
                self.dashboard_mod.defect_counts    = self.defect_counts
                print("[Main] Report generator ready ✓")
            else:
                self.report = None
        except Exception as e:
            print(f"[Main] Report failed: {e}")
            self.report = None

        try:
            if LEARNER_AVAILABLE:
                self.learner = OnlineLearner()
                self.dashboard_mod.learner = self.learner
                print("[Main] Online learner ready ✓")
            else:
                self.learner = None
        except Exception as e:
            print(f"[Main] Learner failed: {e}")
            self.learner = None

        try:
            if VOICE_AVAILABLE:
                self.voice = VoiceAlertManager()
                self.voice.start()
                self.dashboard_mod.voice_mgr = self.voice
                print("[Main] Voice ready ✓")
            else:
                self.voice = None
        except Exception as e:
            print(f"[Main] Voice failed: {e}")
            self.voice = None

        try:
            if SMS_AVAILABLE:
                self.sms = SMSAlertManager()
                self.dashboard_mod.sms_mgr = self.sms
                print("[Main] SMS ready ✓")
            else:
                self.sms = None
        except Exception as e:
            print(f"[Main] SMS failed: {e}")
            self.sms = None

        self._setup_gpio()
        print("\n[Main] All systems initialised ✓\n")

    def _setup_gpio(self):
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            GPIO.setup(LED_GREEN,  GPIO.OUT)
            GPIO.setup(LED_YELLOW, GPIO.OUT)
            GPIO.setup(LED_RED,    GPIO.OUT)
            GPIO.setup(BUZZER_PIN, GPIO.OUT)
            self._set_leds("SAFE")
            print("[Main] GPIO ready ✓")
        except Exception as e:
            print(f"[Main] GPIO failed: {e}")

    def _set_leds(self, status):
        try:
            import RPi.GPIO as GPIO
            GPIO.output(LED_GREEN,  status == "SAFE")
            GPIO.output(LED_YELLOW, status == "WARNING")
            GPIO.output(LED_RED,    status == "DANGER")
            if status == "DANGER":
                GPIO.output(BUZZER_PIN, True)
                time.sleep(0.1)
                GPIO.output(BUZZER_PIN, False)
        except Exception:
            pass

    def _demo_data(self, t):
        import math
        from datetime import datetime
        return {
            "timestamp":datetime.now().isoformat(),
            "accel_x":round(0.1+0.05*math.sin(t),3),
            "accel_y":round(0.2+0.05*math.cos(t),3),
            "accel_z":round(9.8+0.1*math.sin(t*0.5),3),
            "magnitude":round(0.3+0.1*abs(math.sin(t*0.3)),3),
            "temperature":round(35.0+2.0*math.sin(t*0.1),2),
            "ambient":round(28.0+1.0*math.sin(t*0.05),2),
            "distance":round(150+10*math.sin(t*0.2),1),
            "weight":round(50.0+5.0*math.sin(t*0.15),2),
            "latitude":13.0827,"longitude":80.2707,
            "speed":round(abs(20*math.sin(t*0.1)),1),
            "gps_fix":True
        }

    def _run_loop(self):
        t=0
        log_interval=0
        print("[Main] Processing loop started ✓")

        while self.running:
            try:
                if self.sensors:
                    data = self.sensors.get_data()
                else:
                    data = self._demo_data(t)
                    t += 0.1

                cam_frame = self.camera.get_frame() if self.camera else None
                inference_result = self.inference.run_all(data, frame=cam_frame)

                if self.learner:
                    self.learner.add_sample(
                        data["accel_x"],data["accel_y"],data["accel_z"],
                        inference_result["vibration_class"]
                    )

                self.mag_history.append(data["magnitude"])
                if len(self.mag_history) > 100:
                    self.mag_history.pop(0)
                rul = self.inference.estimate_rul(self.mag_history)

                score          = self.alert_mgr.compute_health_score(data)
                alerts, status = self.alert_mgr.check_alerts(data, score)

                if self.camera:
                    cam = self.camera.get_status()
                    obstacle_count = cam["obstacle_count"]
                    if obstacle_count > 0:
                        alerts.append({
                            "type":"OBSTACLE","severity":"DANGER",
                            "message":f"Camera: {obstacle_count} obstacle(s)!"
                        })
                        score  = max(0, score - 30)
                        status = "DANGER"
                else:
                    obstacle_count = 0

                # YOLOv8 / Transformer vision results (from run_all)
                crack_count     = inference_result.get("crack_count", 0)
                surface_anomaly = inference_result.get("surface_anomaly", False)
                if crack_count > 0:
                    alerts.append({
                        "type":"CRACK","severity":"DANGER",
                        "message":f"YOLOv8: {crack_count} crack(s) detected!"
                    })
                    score  = max(0, score - 25)
                    status = "DANGER"
                if surface_anomaly:
                    alerts.append({
                        "type":"SURFACE_ANOMALY","severity":"WARNING",
                        "message":"Transformer: surface anomaly detected"
                    })
                    if status == "SAFE":
                        status = "WARNING"

                vc = inference_result["vibration_class"]
                if vc != "NORMAL" and vc in self.defect_counts:
                    self.defect_counts[vc] += 1
                if inference_result["thermal_anomaly"]:
                    self.defect_counts["THERMAL"] += 1

                self._set_leds(status)

                learner_status = {}
                if self.learner:
                    learner_status = self.learner.get_status()

                self.dashboard_mod.latest_data.update({
                    "timestamp":data["timestamp"],
                    "magnitude":data["magnitude"],
                    "temperature":data["temperature"],
                    "distance":data["distance"],
                    "weight":data["weight"],
                    "latitude":data["latitude"],
                    "longitude":data["longitude"],
                    "speed":data.get("speed",0),
                    "health_score":score,"status":status,
                    "vibration_class":inference_result["vibration_class"],
                    "thermal_anomaly":inference_result["thermal_anomaly"],
                    "rul_days":rul,"obstacle_count":obstacle_count,
                    "gps_fix":data.get("gps_fix",False),
                    "learner":learner_status,
                    # --- new v2 model outputs ---
                    "rf_fault_class":inference_result.get("rf_fault_class","NORMAL"),
                    "rf_confidence":inference_result.get("rf_confidence",0),
                    "lstm_prediction":inference_result.get("lstm_prediction",0),
                    "lstm_error":inference_result.get("lstm_error",0),
                    "crack_count":crack_count,
                    "surface_anomaly":surface_anomaly,
                    "surface_score":inference_result.get("surface_score",0),
                    # --- alerts ---
                    "alerts":[{"type":a["type"],"severity":a["severity"],
                              "message":a["message"]} for a in alerts]
                })

                if self.display:
                    self.display.update(self.dashboard_mod.latest_data)
                if self.email:
                    self.email.check_and_send(self.dashboard_mod.latest_data)
                if self.voice:
                    self.voice.check_and_speak(self.dashboard_mod.latest_data)
                if self.sms:
                    self.sms.check_and_send(self.dashboard_mod.latest_data)

                if self.report and time.time()-self.last_report_time > 3600:
                    recent = get_recent_alerts(20)
                    self.report.generate_and_send(
                        self.dashboard_mod.latest_data,
                        self.defect_counts, recent
                    )
                    self.last_report_time = time.time()

                log_interval += 1
                if log_interval >= 20:
                    log_reading(data, score, status)
                    if rul < 30:
                        log_maintenance(
                            "RUL_WARNING",
                            f"Estimated {rul} days remaining", rul
                        )
                    log_interval = 0

                print(
                    f"[{data['timestamp'][-8:]}] "
                    f"Score:{score:3d} {status:7s} | "
                    f"Vib:{data['magnitude']:.2f}g "
                    f"({inference_result['vibration_class']}) | "
                    f"RF:{inference_result.get('rf_fault_class','-')} | "
                    f"Cam:{obstacle_count} Crack:{crack_count} | "
                    f"Samples:{learner_status.get('total_samples',0)} | "
                    f"RUL:{rul}d"
                )

                time.sleep(INFERENCE_INTERVAL)

            except Exception as e:
                print(f"[Main] Loop error: {e}")
                time.sleep(1)

    def _push_loop(self):
        print("[Main] Push loop started ✓")
        while self.running:
            try:
                self.socketio.emit('update', self.dashboard_mod.latest_data)
            except Exception:
                pass
            time.sleep(0.5)

    def start(self):
        self.running = True
        if self.sensors: self.sensors.start()

        if self.email:
            threading.Thread(
                target=self.email._send,
                args=(
                    "✅ RailNeuron — System Online",
                    "RailNeuron online.\n"
                    "Dashboard: http://192.168.137.182:5000"
                ),
                daemon=True
            ).start()

        threading.Thread(target=self._run_loop, daemon=True).start()
        threading.Thread(target=self._push_loop, daemon=True).start()

        print(f"\n[Main] Dashboard → http://192.168.137.182:5000\n")

        self.socketio.run(
            self.app, host=FLASK_HOST, port=FLASK_PORT,
            debug=False, allow_unsafe_werkzeug=True
        )

    def stop(self):
        self.running = False
        if self.sensors: self.sensors.stop()
        if self.camera:  self.camera.stop()
        if self.display: self.display.stop()
        if self.voice:   self.voice.stop()
        try:
            import RPi.GPIO as GPIO
            GPIO.cleanup()
        except Exception:
            pass
        print("\n[Main] RailNeuron stopped.")


if __name__ == "__main__":
    system = RailNeuron()
    try:
        system.start()
    except KeyboardInterrupt:
        system.stop()
