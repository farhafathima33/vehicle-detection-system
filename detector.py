from ultralytics import YOLO
import config

model = YOLO("yolov8n.pt")  # lightweight model

def detect(frame):
    results = model(frame)[0]

    detections = []

    for r in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = r

        if int(class_id) in config.VEHICLE_CLASSES and score > config.CONFIDENCE_THRESHOLD:
            detections.append([int(x1), int(y1), int(x2), int(y2)])

    return detections