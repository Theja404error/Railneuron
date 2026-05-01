"""
RailNeuron - YOLOv8-nano Railway Defect Detection [FIXED PATHS]
Output: yolov8_railway.pt + yolov8_railway.tflite
"""

import os
import shutil
from ultralytics import YOLO

DATASET_DIR = "datasets/railway crack detection.v1i.yolov8"
DATASET_YAML = os.path.join(DATASET_DIR, "data.yaml")
MODEL_OUTPUT_DIR = "models"
EPOCHS = 50
IMG_SIZE = 640
BATCH_SIZE = 16

def fix_yaml_paths():
    """Fix Roboflow's relative paths to absolute paths."""
    abs_dataset_dir = os.path.abspath(DATASET_DIR).replace("\\", "/")
    
    with open(DATASET_YAML, 'r') as f:
        print(f"Original data.yaml:\n{f.read()}\n")
    
    fixed_content = f"""train: {abs_dataset_dir}/train/images
val: {abs_dataset_dir}/valid/images
test: {abs_dataset_dir}/test/images

nc: 1
names: ['crack']
"""
    with open(DATASET_YAML, 'w') as f:
        f.write(fixed_content)
    print(f"Updated data.yaml:\n{fixed_content}\n")

def main():
    print("=" * 60)
    print("RailNeuron - YOLOv8-nano Railway Defect Training")
    print("=" * 60)
    
    if not os.path.exists(DATASET_YAML):
        print(f"[ERROR] data.yaml not found: {DATASET_YAML}")
        return
    
    print("\n[1/3] Fixing dataset paths in data.yaml...")
    fix_yaml_paths()
    
    print("\n[2/3] Loading YOLOv8-nano...")
    model = YOLO('yolov8n.pt')
    
    print("\n[3/3] Training...")
    results = model.train(
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        name='railway_defect',
        project='outputs/yolo_runs',
        device=0,
        patience=15,
        save=True,
        verbose=True
    )
    
    best_model_path = os.path.join('outputs/yolo_runs', 'railway_defect', 'weights', 'best.pt')
    
    if not os.path.exists(best_model_path):
        runs_dir = 'outputs/yolo_runs'
        if os.path.exists(runs_dir):
            for run in sorted(os.listdir(runs_dir), reverse=True):
                candidate = os.path.join(runs_dir, run, 'weights', 'best.pt')
                if os.path.exists(candidate):
                    best_model_path = candidate
                    break
    
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    final_pt = os.path.join(MODEL_OUTPUT_DIR, "yolov8_railway.pt")
    shutil.copy(best_model_path, final_pt)
    print(f"\n[SAVED] {final_pt}")
    
    print("\n[BONUS] Exporting to TFLite...")
    try:
        best_model = YOLO(best_model_path)
        tflite_path = best_model.export(format='tflite', imgsz=IMG_SIZE)
        final_tflite = os.path.join(MODEL_OUTPUT_DIR, "yolov8_railway.tflite")
        if os.path.exists(tflite_path):
            shutil.copy(tflite_path, final_tflite)
            print(f"[SAVED] {final_tflite}")
    except Exception as e:
        print(f"[WARN] TFLite export failed: {e}")
        print(f"[INFO] Manual export: yolo export model={final_pt} format=tflite imgsz={IMG_SIZE}")
    
    print("\n" + "=" * 60)
    print("DONE! YOLOv8 trained successfully.")
    print("=" * 60)

if __name__ == "__main__":
    main()