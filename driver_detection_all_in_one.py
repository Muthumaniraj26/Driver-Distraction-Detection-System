import cv2
import time
from ultralytics import YOLO
import argparse
import os

# Load model
MODEL_PATH = "yolov8n.pt"  # Change this to your best.pt if trained already
model = YOLO(MODEL_PATH)

# Class mapping
CLASS_NAMES = [
    "drinking",
    "hair and makeup",
    "operating the radio",
    "reaching behind",
    "safe driving",
    "talking on the phone",
    "talking to passenger",
    "texting"
]


DISTRACTIONS = [name for name in CLASS_NAMES if name != "safe driving"]


def detect_distraction(frame):
    results = model(frame, imgsz=640)[0]
    for box in results.boxes:
        cls_id = int(box.cls[0])
        
        # Validate class ID
        if cls_id >= len(CLASS_NAMES):
            print(f"⚠️ Invalid class ID {cls_id} — skipping")
            continue

        cls_name = CLASS_NAMES[cls_id]
        conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = (0, 0, 255) if cls_name in DISTRACTIONS else (0, 255, 0)
        label = f"{cls_name} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def run_detection(source=0):
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {source}")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream or cannot read frame.")
            break

        frame = detect_distraction(frame)
        cv2.imshow("Driver Distraction Detection", frame)

        if cv2.waitKey(1) == 27:  # ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Driver Distraction Detection")
    parser.add_argument("--source", type=str, default="0",
                        help="0 for webcam or path to video file")
    args = parser.parse_args()

    source = 0 if args.source == "0" else args.source
    run_detection(source)
