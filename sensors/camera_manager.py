
import subprocess
import threading
import time
import cv2
import numpy as np

FRAME_PATH = "/home/bimbo/railneuron/data/current_frame.jpg"

class CameraManager:
    def __init__(self):
        self.running        = False
        self.latest_frame   = None
        self.obstacle_count = 0
        self.detections     = []
        self.lock           = threading.Lock()
        print("[Camera] Initialised ✓")

    def _capture_frame(self):
        try:
            r = subprocess.run([
                "rpicam-still",
                "-o", FRAME_PATH,
                "--timeout", "300",
                "--nopreview",
                "--width", "640",
                "--height", "480"
            ], capture_output=True, timeout=5)
            return r.returncode == 0
        except Exception as e:
            print(f"[Camera] Capture error: {e}")
            return False

    def _detect(self, frame):
        dets = []
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 30, 100)
            kernel = np.ones((3, 3), np.uint8)
            dilated = cv2.dilate(edges, kernel, iterations=2)
            contours, _ = cv2.findContours(
                dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 500:
                    x, y, w, h = cv2.boundingRect(cnt)
                    aspect = w / (h + 1e-6)
                    if 0.1 < aspect < 10:
                        dets.append({
                            "bbox": [x, y, w, h],
                            "area": int(area),
                            "label": "OBSTACLE"
                        })
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                        cv2.putText(frame, "OBSTACLE",
                            (x, max(y-10, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            h_f, w_f = frame.shape[:2]
            cv2.line(frame, (w_f//2, 0), (w_f//2, h_f), (0, 255, 0), 1)
            cv2.putText(frame, f"Obstacles: {len(dets)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        except Exception as e:
            print(f"[Camera] Detect error: {e}")
        return dets, frame

    def _loop(self):
        print("[Camera] Loop started ✓")
        while self.running:
            try:
                if self._capture_frame():
                    frame = cv2.imread(FRAME_PATH)
                    if frame is not None:
                        dets, ann = self._detect(frame)
                        cv2.imwrite(
                            FRAME_PATH.replace('.jpg', '_ann.jpg'), ann
                        )
                        with self.lock:
                            self.latest_frame   = frame
                            self.detections     = dets
                            self.obstacle_count = len(dets)
                        if dets:
                            print(f"[Camera] {len(dets)} obstacle(s)!")
                        else:
                            print("[Camera] Track clear ✓")
                time.sleep(2)
            except Exception as e:
                print(f"[Camera] Loop error: {e}")
                time.sleep(3)

    def get_status(self):
        with self.lock:
            return {
                "obstacle_count": self.obstacle_count,
                "detections":     self.detections.copy(),
                "has_frame":      self.latest_frame is not None
            }

    def get_frame(self):
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()
        print("[Camera] Started ✓")

    def stop(self):
        self.running = False
        print("[Camera] Stopped.")


if __name__ == "__main__":
    cam = CameraManager()
    cam.start()
    try:
        while True:
            s = cam.get_status()
            print(f"Obstacles: {s['obstacle_count']} | Frame: {s['has_frame']}")
            time.sleep(2)
    except KeyboardInterrupt:
        cam.stop()
