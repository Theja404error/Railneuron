import time
import RPi.GPIO as GPIO

TRIG = 23
ECHO = 24

GPIO.setmode(GPIO.BCM)
GPIO.setup(TRIG, GPIO.OUT)
GPIO.setup(ECHO, GPIO.IN)

print("HC-SR04 Ultrasonic Sensor Test — RailNeuron")
print("=" * 45)
print("Press Ctrl+C to stop\n")

def measure_distance():
    GPIO.output(TRIG, False)
    time.sleep(0.002)

    GPIO.output(TRIG, True)
    time.sleep(0.00001)
    GPIO.output(TRIG, False)

    timeout = time.time() + 0.04
    while GPIO.input(ECHO) == 0:
        if time.time() > timeout:
            return None
    pulse_start = time.time()

    timeout = time.time() + 0.04
    while GPIO.input(ECHO) == 1:
        if time.time() > timeout:
            return None
    pulse_end = time.time()

    distance = (pulse_end - pulse_start) * 17150
    return round(distance, 1)

try:
    while True:
        dist = measure_distance()

        if dist is None:
            print("  ✗ No echo received — check wiring")
        else:
            print(f"Distance: {dist} cm")
            if dist < 30:
                print("  ⚠ OBSTACLE DETECTED!")
            else:
                print("  ✓ Track clear")

        time.sleep(0.5)

except KeyboardInterrupt:
    GPIO.cleanup()
    print("\nTest stopped. GPIO cleaned up.")

