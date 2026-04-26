import threading
import time
from datetime import datetime

try:
    from luma.core.interface.serial import i2c
    from luma.oled.device import sh1106
    from luma.core.render import canvas
    from PIL import ImageFont
    DISPLAY_AVAILABLE = True
except Exception as e:
    print(f"[Display] Library not available: {e}")
    DISPLAY_AVAILABLE = False


class DisplayManager:
    def __init__(self):
        self.running  = False
        self.data     = {}
        self.lock     = threading.Lock()
        self.device   = None
        self._init_display()

    def _init_display(self):
        if not DISPLAY_AVAILABLE:
            print("[Display] Libraries missing — skipped")
            return
        try:
            serial     = i2c(port=1, address=0x3C)
            self.device = sh1106(serial)
            print("[Display] SH1106 OLED ready ✓")
        except Exception as e:
            print(f"[Display] Init failed: {e}")
            self.device = None

    def update(self, data):
        with self.lock:
            self.data = data.copy()

    def _draw(self):
        if self.device is None:
            return
        with self.lock:
            d = self.data.copy()

        if not d:
            return

        try:
            status   = d.get("status", "SAFE")
            score    = d.get("health_score", 100)
            vib      = d.get("magnitude", 0.0)
            temp     = d.get("temperature", 0.0)
            vib_cls  = d.get("vibration_class", "NORMAL")
            rul      = d.get("rul_days", 365)
            obs      = d.get("obstacle_count", 0)
            ts       = d.get("timestamp", "")[-8:]

            with canvas(self.device) as draw:
                # Header bar
                draw.rectangle(
                    (0, 0, 127, 12), fill="white"
                )
                draw.text(
                    (2, 1),
                    f"RailNeuron  {ts}",
                    fill="black"
                )

                # Status + score
                draw.text(
                    (0, 15),
                    f"Status : {status}",
                    fill="white"
                )
                draw.text(
                    (0, 25),
                    f"Health : {score}%",
                    fill="white"
                )

                # Health bar
                bar_w = int(score * 100 / 100)
                draw.rectangle(
                    (0, 35, 100, 40), outline="white"
                )
                draw.rectangle(
                    (0, 35, bar_w, 40), fill="white"
                )

                # Sensor readings
                draw.text(
                    (0, 43),
                    f"Vib:{vib:.2f}g {vib_cls[:6]}",
                    fill="white"
                )
                draw.text(
                    (0, 53),
                    f"Tmp:{temp:.1f}C RUL:{rul}d",
                    fill="white"
                )

                # Obstacle warning
                if obs > 0:
                    draw.rectangle(
                        (80, 15, 127, 30), fill="white"
                    )
                    draw.text(
                        (82, 17),
                        f"OBS:{obs}",
                        fill="black"
                    )

        except Exception as e:
            print(f"[Display] Draw error: {e}")

    def _loop(self):
        print("[Display] Loop started ✓")
        while self.running:
            self._draw()
            time.sleep(0.5)

    def start(self):
        self.running = True
        threading.Thread(
            target=self._loop, daemon=True
        ).start()
        print("[Display] Started ✓")

    def stop(self):
        self.running = False
        if self.device:
            self.device.cleanup()
        print("[Display] Stopped.")


if __name__ == "__main__":
    dm = DisplayManager()
    dm.start()

    # Test with dummy data
    test = {
        "status":          "SAFE",
        "health_score":    92,
        "magnitude":       0.45,
        "temperature":     34.2,
        "vibration_class": "NORMAL",
        "rul_days":        365,
        "obstacle_count":  0,
        "timestamp":       datetime.now().isoformat()
    }
    dm.update(test)
    print("Displaying test data — press Ctrl+C to stop")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        dm.stop()
