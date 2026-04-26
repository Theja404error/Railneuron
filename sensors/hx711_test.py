import RPi.GPIO as GPIO
import time

DOUT = 6
SCK  = 5

GPIO.setmode(GPIO.BCM)
GPIO.setup(DOUT, GPIO.IN)
GPIO.setup(SCK,  GPIO.OUT)

print("HX711 Load Cell Test — RailNeuron")
print("=" * 38)
print("Press Ctrl+C to stop\n")

def read_hx711():
    while GPIO.input(DOUT) == 1:
        pass

    data = 0
    for _ in range(24):
        GPIO.output(SCK, True)
        data = (data << 1) | GPIO.input(DOUT)
        GPIO.output(SCK, False)

    GPIO.output(SCK, True)
    GPIO.output(SCK, False)

    if data & 0x800000:
        data -= 0x1000000

    return data

# Tare (zero) on startup
print("Taring... keep load cell empty")
tare_samples = [read_hx711() for _ in range(10)]
tare = sum(tare_samples) / len(tare_samples)
SCALE = 1.0  # calibration factor — adjust after physical calibration
print(f"Tare value: {tare:.0f}\n")

try:
    while True:
        raw = read_hx711()
        weight = (raw - tare) / SCALE

        print(f"Raw: {raw}  |  Weight: {weight:.1f} kg")

        if weight > 500:
            print("  ⚠ OVERLOAD WARNING!")
        else:
            print("  ✓ Load normal")

        time.sleep(0.5)

except KeyboardInterrupt:
    GPIO.cleanup()
    print("\nTest stopped. GPIO cleaned up.")
