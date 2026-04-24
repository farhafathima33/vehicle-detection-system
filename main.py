import cv2
import config
from detector import detect
from tracker import Tracker
from utils import draw_box
import os

# Load video
cap = cv2.VideoCapture("input/vehicle_video.mp4")

# Ensure output folder exists
os.makedirs("output", exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output/result.avi", fourcc, 20.0, (800, 500))

if not out.isOpened():
    print("Error: VideoWriter not working")
    exit()

# Check if video opened
if not cap.isOpened():
    print("Error: Video not found")
    exit()   # ✅ IMPORTANT: stop execution if video not found

tracker = Tracker()

count = 0
crossed_ids = set()

# (Optional but recommended) for direction-based counting
object_prev_y = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 500))

    detections = detect(frame)
    tracked_objects = tracker.update(detections)

    # Draw counting line
    cv2.line(frame, (0, config.LINE_POSITION), (800, config.LINE_POSITION), (0, 0, 255), 2)

    for obj in tracked_objects:
        x1, y1, x2, y2, obj_id = obj
        draw_box(frame, x1, y1, x2, y2, obj_id)

        cy = (y1 + y2) // 2

        # ✅ Store previous position (helps avoid wrong counting)
        if obj_id not in object_prev_y:
            object_prev_y[obj_id] = cy

        prev_y = object_prev_y[obj_id]

        # ✅ Better counting logic (crossing line)
        if prev_y < config.LINE_POSITION and cy >= config.LINE_POSITION:
            if obj_id not in crossed_ids:
                count += 1
                crossed_ids.add(obj_id)

        # Update previous position
        object_prev_y[obj_id] = cy
    
    
    # Display count
    cv2.putText(frame, f'Count: {count}', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    out.write(frame)

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
out.release()