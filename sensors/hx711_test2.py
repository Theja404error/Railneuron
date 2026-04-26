import time
import sys
sys.path.append('/home/bimbo/railneuron')

# Using RPi.GPIO bit-bang with better timing
import RPi.GPIO as GPIO

DOUT = 6
SCK  = 5

GPIO.setmode(GPIO.BCM)
GPIO.setup(DOUT, GPIO.IN)
GPIO.setup(SCK,  GPIO.OUT)
GPIO.output(SCK, False)

def read_raw():
    # Wait for DOUT to go LOW (ready)
    timeout = time.time() + 1.0
    while GPIO.input(DOUT) == 1:
        if time.time() > timeout:
            return None
    
    data = 0
    for _ in range(24):
        GPIO.output(SCK, True)
        time.sleep(0.000001)
        data = (data << 1) | GPIO.input(DOUT)
        GPIO.output(SCK, False)
        time.sleep(0.000001)
    
    # 25th pulse — gain 128
    GPIO.output(SCK, True)
    time.sleep(0.000001)
    GPIO.output(SCK, False)
    time.sleep(0.000001)
    
    # Convert 2s complement
    if data & 0x800000:
        data = data - (1 << 24)
    
    return data

print("HX711 Raw Test")
print("Taring — keep load cell still...")
time.sleep(1)

# Tare with better sampling
samples = []
for i in range(20):
    val = read_raw()
    if val is not None:
        samples.append(val)
        print(f"  Sample {i+1}: {val}")
    time.sleep(0.1)

if not samples:
    print("ERROR: No valid readings!")
    GPIO.cleanup()
    sys.exit(1)

tare = sum(samples) / len(samples)
print(f"\nTare: {tare:.0f}  ({len(samples)} valid samples)")
print("Now press on load cell...\n")

try:
    while True:
        val = read_raw()
        if val is not None:
            diff = val - tare
            print(f"Raw: {val}  |  Diff from tare: {diff:.0f}")
        time.sleep(0.3)
except KeyboardInterrupt:
    GPIO.cleanup()
    print("\nDone.")
