import time
import board
import busio
import adafruit_adxl34x

# Init I2C
i2c = busio.I2C(board.SCL, board.SDA)
accelerometer = adafruit_adxl34x.ADXL345(i2c)

print("ADXL345 Vibration Sensor Test — RailNeuron")
print("=" * 45)
print("Press Ctrl+C to stop\n")

try:
    while True:
        x, y, z = accelerometer.acceleration
        magnitude = (x**2 + y**2 + z**2) ** 0.5

        print(f"X: {x:+.2f}g  Y: {y:+.2f}g  Z: {z:+.2f}g  |  Magnitude: {magnitude:.2f}g")

        if magnitude > 2.5:
            print("  ⚠ HIGH VIBRATION DETECTED!")
        elif magnitude > 1.5:
            print("  ⚡ Moderate vibration")
        else:
            print("  ✓ Normal")

        time.sleep(0.1)

except KeyboardInterrupt:
    print("\nTest stopped.")
