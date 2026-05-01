"""
RailNeuron - YOLOv8 .pt -> .tflite export
Workaround for python -m ultralytics not working on this install.
"""
import os
import shutil
from ultralytics import YOLO

PT_MODEL = "models/yolov8_railway.pt"
TFLITE_DEST = "models/yolov8_railway.tflite"

print(f"[1/3] Loading {PT_MODEL}...")
model = YOLO(PT_MODEL)

print(f"\n[2/3] Exporting to TFLite (imgsz=640)...")
print("  This will: PyTorch -> ONNX -> TF SavedModel -> TFLite")
print("  First run takes 5-10 min while deps install. Be patient.\n")
exported_path = model.export(format="tflite", imgsz=640)
print(f"\n[OK] Export returned: {exported_path}")

print(f"\n[3/3] Copying to {TFLITE_DEST}...")
# Ultralytics dumps the float32 .tflite inside a saved_model folder
# Try common locations
candidates = [
    exported_path,  # Sometimes the API returns the path directly
    "models/yolov8_railway_saved_model/yolov8_railway_float32.tflite",
    "models/yolov8_railway_float32.tflite",
    "yolov8_railway_saved_model/yolov8_railway_float32.tflite",
]

src = None
for p in candidates:
    if p and os.path.isfile(str(p)):
        src = str(p)
        break

if src is None:
    # Last-ditch search
    print("  [INFO] Searching for the .tflite output...")
    for root, _, files in os.walk("models"):
        for f in files:
            if f.endswith(".tflite") and "yolov8" in f.lower():
                full = os.path.join(root, f)
                print(f"  [FOUND] {full}")
                if src is None:
                    src = full

if src and os.path.isfile(src):
    shutil.copy(src, TFLITE_DEST)
    size_mb = os.path.getsize(TFLITE_DEST) / (1024 * 1024)
    print(f"[SAVED] {TFLITE_DEST} ({size_mb:.2f} MB)")
else:
    print("[WARN] Could not locate the .tflite file automatically.")
    print("       Check models/yolov8_railway_saved_model/ manually.")

print("\n" + "=" * 50)
print("DONE.")
print("=" * 50)
