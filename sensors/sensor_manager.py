import time
import threading
import board
import busio
import RPi.GPIO as GPIO
import adafruit_adxl34x
import adafruit_mlx90614
import serial
import pynmea2
from datetime import datetime
import sys
sys.path.append('/home/bimbo/railneuron')
from config import *

class SensorManager:
    def __init__(self):
        self.data = {
            "timestamp":   datetime.now().isoformat(),
            "accel_x":     0.0,
            "accel_y":     0.0,
            "accel_z":     0.0,
            "magnitude":   0.0,
            "temperature": 0.0,
            "ambient":     0.0,
            "distance":    999.0,
            "weight":      0.0,
            "latitude":    13.0827,
            "longitude":   80.2707,
            "speed":       0.0,
            "gps_fix":     False
        }
        self.running     = False
        self.lock        = threading.Lock()
        self.hx711_ready = False
        self.gps_ready   = False
        self.hx711_tare  = 0
        self._init_hardware()

    def _init_hardware(self):
        print("[SensorManager] Initialising hardware...")

        # I2C sensors
        self.i2c   = busio.I2C(board.SCL, board.SDA)
        self.accel = adafruit_adxl34x.ADXL345(self.i2c)
        self.therm = adafruit_mlx90614.MLX90614(self.i2c)
        print("[SensorManager] I2C sensors ready ✓")

        # GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(TRIG_PIN,   GPIO.OUT)
        GPIO.setup(ECHO_PIN,   GPIO.IN)
        GPIO.setup(LED_GREEN,  GPIO.OUT)
        GPIO.setup(LED_YELLOW, GPIO.OUT)
        GPIO.setup(LED_RED,    GPIO.OUT)
        GPIO.setup(BUZZER_PIN, GPIO.OUT)
        GPIO.output(LED_GREEN,  False)
        GPIO.output(LED_YELLOW, False)
        GPIO.output(LED_RED,    False)
        GPIO.output(BUZZER_PIN, False)
        print("[SensorManager] GPIO ready ✓")

        # HX711 — optional
        try:
            GPIO.setup(HX711_DOUT, GPIO.IN)
            GPIO.setup(HX711_SCK,  GPIO.OUT)
            self._tare_hx711()
            self.hx711_ready = True
            print("[SensorManager] HX711 ready ✓")
        except Exception as e:
            self.hx711_ready = False
            print(f"[SensorManager] HX711 skipped: {e}")

        # GPS — optional
        try:
            self.gps_serial = serial.Serial(
                GPS_PORT, GPS_BAUD, timeout=1
            )
            self.gps_ready = True
            print("[SensorManager] GPS ready ✓")
        except Exception as e:
            self.gps_serial = None
            self.gps_ready  = False
            print(f"[SensorManager] GPS skipped: {e}")

        print("[SensorManager] Hardware init complete ✓\n")

    def _tare_hx711(self):
        samples = [self._raw_hx711() for _ in range(10)]
        self.hx711_tare = sum(samples) / len(samples)

    def _raw_hx711(self):
        timeout = time.time() + 1.0
        while GPIO.input(HX711_DOUT) == 1:
            if time.time() > timeout:
                return 0
        data = 0
        for _ in range(24):
            GPIO.output(HX711_SCK, True)
            time.sleep(0.000001)
            data = (data << 1) | GPIO.input(HX711_DOUT)
            GPIO.output(HX711_SCK, False)
            time.sleep(0.000001)
        GPIO.output(HX711_SCK, True)
        time.sleep(0.000001)
        GPIO.output(HX711_SCK, False)
        if data & 0x800000:
            data -= 0x1000000
        return data

    def _read_distance(self):
        try:
            GPIO.output(TRIG_PIN, False)
            time.sleep(0.002)
            GPIO.output(TRIG_PIN, True)
            time.sleep(0.00001)
            GPIO.output(TRIG_PIN, False)
            timeout = time.time() + 0.04
            while GPIO.input(ECHO_PIN) == 0:
                if time.time() > timeout:
                    return 999.0
            start   = time.time()
            timeout = time.time() + 0.04
            while GPIO.input(ECHO_PIN) == 1:
                if time.time() > timeout:
                    return 999.0
            return round((time.time() - start) * 17150, 1)
        except Exception:
            return 999.0

    def _read_gps(self):
        if not self.gps_ready or self.gps_serial is None:
            return
        try:
            line = self.gps_serial.readline().decode(
                "ascii", errors="replace"
            ).strip()
            if line.startswith("$GPRMC") or \
               line.startswith("$GNRMC"):
                msg = pynmea2.parse(line)
                if msg.status == "A":
                    with self.lock:
                        self.data["latitude"]  = msg.latitude
                        self.data["longitude"] = msg.longitude
                        self.data["speed"]     = float(
                            msg.spd_over_grnd or 0
                        )
                        self.data["gps_fix"]   = True
        except Exception:
            pass

    def _read_all(self):
        while self.running:
            try:
                # Accelerometer
                x, y, z  = self.accel.acceleration
                mag       = (x**2 + y**2 + z**2) ** 0.5
                mag_comp  = abs(mag - 9.8)

                # Temperature
                obj_temp  = self.therm.object_temperature
                amb_temp  = self.therm.ambient_temperature

                # Ultrasonic
                dist      = self._read_distance()

                # Load cell
                if self.hx711_ready:
                    raw    = self._raw_hx711()
                    weight = max(0, (raw - self.hx711_tare) / 410.0)
                else:
                    weight = 0.0

                with self.lock:
                    self.data.update({
                        "timestamp":   datetime.now().isoformat(),
                        "accel_x":     round(x,        3),
                        "accel_y":     round(y,        3),
                        "accel_z":     round(z,        3),
                        "magnitude":   round(mag_comp, 3),
                        "temperature": round(obj_temp, 2),
                        "ambient":     round(amb_temp, 2),
                        "distance":    dist,
                        "weight":      round(weight,   2),
                    })

                self._read_gps()
                time.sleep(0.1)

            except Exception as e:
                print(f"[SensorManager] Read error: {e}")
                time.sleep(0.5)

    def get_data(self):
        with self.lock:
            return self.data.copy()

    def start(self):
        self.running = True
        self.thread  = threading.Thread(
            target=self._read_all, daemon=True
        )
        self.thread.start()
        print("[SensorManager] Reading started ✓")

    def stop(self):
        self.running = False
        GPIO.cleanup()
        print("[SensorManager] Stopped. GPIO cleaned up.")


if __name__ == "__main__":
    sm = SensorManager()
    sm.start()
    try:
        while True:
            d = sm.get_data()
            print(
                f"[{d['timestamp'][-8:]}] "
                f"Vib:{d['magnitude']:.3f}g | "
                f"Temp:{d['temperature']:.1f}C | "
                f"Dist:{d['distance']}cm | "
                f"Weight:{d['weight']:.1f}kg"
            )
            time.sleep(0.5)
    except KeyboardInterrupt:
        sm.stop()
