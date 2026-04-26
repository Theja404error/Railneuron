import time
import board
import busio
import adafruit_mlx90614

# Init I2C
i2c = busio.I2C(board.SCL, board.SDA)
sensor = adafruit_mlx90614.MLX90614(i2c)

print("MLX90614 IR Temperature Sensor Test — RailNeuron")
print("=" * 50)
print("Press Ctrl+C to stop\n")

try:
    while True:
        ambient = sensor.ambient_temperature
        object_temp = sensor.object_temperature

        print(f"Ambient: {ambient:.1f}°C  |  Rail Temp: {object_temp:.1f}°C")

        if object_temp > 60.0:
            print("  ⚠ THERMAL ANOMALY — Rail overheating!")
        elif object_temp < -10.0:
            print("  ⚠ THERMAL ANOMALY — Rail too cold!")
        else:
            print("  ✓ Temperature normal")

        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nTest stopped.")
