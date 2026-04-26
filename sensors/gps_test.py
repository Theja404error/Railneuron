import serial
import pynmea2
import time

GPS_PORT = "/dev/serial0"
GPS_BAUD = 9600

print("NEO-6M GPS Sensor Test — RailNeuron")
print("=" * 40)
print("Waiting for GPS fix... (may take 1-2 mins outdoors)")
print("Press Ctrl+C to stop\n")

try:
    ser = serial.Serial(GPS_PORT, GPS_BAUD, timeout=1)

    while True:
        line = ser.readline().decode("ascii", errors="replace").strip()

        if line.startswith("$GPRMC") or line.startswith("$GNRMC"):
            try:
                msg = pynmea2.parse(line)
                if msg.status == "A":
                    print(f"Lat: {msg.latitude:.6f}  Lon: {msg.longitude:.6f}")
                    print(f"Speed: {msg.spd_over_grnd:.1f} knots")
                    print(f"Time: {msg.timestamp}  ✓ GPS Fix active\n")
                else:
                    print("  Searching for satellites...")
            except pynmea2.ParseError:
                pass

        time.sleep(0.1)

except serial.SerialException as e:
    print(f"Serial error: {e}")
    print("Check: GPS connected to GPIO14(TX)/GPIO15(RX)")

except KeyboardInterrupt:
    ser.close()
    print("\nTest stopped.")
