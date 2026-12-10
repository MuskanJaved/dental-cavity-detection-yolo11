"""
Real-time Dental Cavity Detection - laptop webcam / video file demo (YOLO11 best.pt)

Install (ek baar):
    pip install ultralytics opencv-python

Run:
    python realtime_webcam.py --weights best.pt                  # laptop webcam
    python realtime_webcam.py --weights best.pt --source 1       # doosra camera / phone camera (DroidCam etc.)
    python realtime_webcam.py --weights best.pt --source demo_output.mp4   # recorded video

Keys:  q = quit
"""
import argparse
import time

import cv2
from ultralytics import YOLO

CLASS_NAMES = ["cavity", "normal"]
COLORS = {0: (0, 0, 255), 1: (0, 200, 0)}  # BGR


def draw_dashboard(frame, counts, fps):
    h, w = frame.shape[:2]
    sc = max(0.5, w / 1000)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (int(300 * sc), int(105 * sc)), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    cv2.putText(frame, f"Cavity: {counts[0]}", (int(10 * sc), int(32 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, (0, 0, 255), 2)
    cv2.putText(frame, f"Normal: {counts[1]}", (int(10 * sc), int(64 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, (0, 220, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (int(10 * sc), int(94 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * sc, (255, 255, 255), 2)
    if counts[0] > 0:
        cv2.rectangle(frame, (0, h - int(42 * sc)), (w, h), (0, 0, 200), -1)
        cv2.putText(frame, "ALERT: CAVITY DETECTED", (int(10 * sc), h - int(12 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--source", default="0", help="0 = webcam, ya video file ka path")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Camera/video open nahi hui: {args.source}")

    fps_s = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        counts = {0: 0, 1: 0}
        th = max(2, frame.shape[1] // 400)
        for b in r.boxes:
            c = int(b.cls[0]); s = float(b.conf[0])
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            counts[c] += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[c], th)
            cv2.putText(frame, f"{CLASS_NAMES[c]} {s:.2f}", (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c], 1)
        inst = 1.0 / max(time.time() - t0, 1e-6)
        fps_s = inst if fps_s == 0 else 0.9 * fps_s + 0.1 * inst
        draw_dashboard(frame, counts, fps_s)
        cv2.imshow("Dental Cavity Detection (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
