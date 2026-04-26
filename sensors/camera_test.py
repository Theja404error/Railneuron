import subprocess
import os
import cv2
import numpy as np
import time

FRAME_PATH = "/home/bimbo/railneuron/data/current_frame.jpg"

def capture_frame():
    try:
        result = subprocess.run([
            "rpicam-still",
            "-o", FRAME_PATH,
            "--timeout", "500",
            "--nopreview",
            "--width",  "640",
            "--height", "480"
        ], capture_output=True, timeout=5)
        return result.returncode == 0
    except Exception as e:
        print(f"Capture error: {e}")
        return False

def read_frame():
    if os.path.exists(FRAME_PATH):
        frame = cv2.imread(FRAME_PATH)
        return frame
    return None

def detect_obstacles(frame):
    if frame is None:
        return [], frame

    detections = []
    h, w = frame.shape[:2]

    # Convert to grayscale for basic detection
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 2000:  # filter small noise
            x, y, bw, bh = cv2.boundingRect(cnt)
            detections.append({
                "bbox":  [x, y, bw, bh],
                "area":  area,
                "label": "OBSTACLE"
            })
            # Draw on frame
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 0, 255), 2)
            cv2.putText(
                frame, f"OBSTACLE {area:.0f}",
                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 255), 1
            )

    # Draw center line (track centerline)
    cv2.line(frame, (w//2, 0), (w//2, h), (0, 255, 0), 1)
    cv2.putText(
        frame, f"Obstacles: {len(detections)}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    return detections, frame

print("Pi Camera V2 Test — RailNeuron")
print("=" * 40)
print("Capturing frames with obstacle detection...")
print("Press Ctrl+C to stop\n")

count = 0
try:
    while True:
        start = time.time()

        if capture_frame():
            frame = read_frame()
            if frame is not None:
                detections, annotated = detect_obstacles(frame)
                elapsed = time.time() - start

                print(f"Frame {count:3d} | "
                      f"Size: {frame.shape[1]}x{frame.shape[0]} | "
                      f"Obstacles: {len(detections)} | "
                      f"Time: {elapsed:.2f}s")

                if detections:
                    for d in detections:
                        print(f"  → OBSTACLE at {d['bbox']} "
                              f"area={d['area']:.0f}")

                # Save annotated frame
                out_path = FRAME_PATH.replace(
                    '.jpg', f'_annotated.jpg'
                )
                cv2.imwrite(out_path, annotated)
                count += 1
            else:
                print("Could not read frame")
        else:
            print("Capture failed — retrying...")

        time.sleep(1)

except KeyboardInterrupt:
    print(f"\nStopped. Total frames: {count}")
