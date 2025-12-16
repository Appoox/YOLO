from ultralytics import YOLO
import cv2
import numpy as np

# Load YOLOv8 segmentation model
model = YOLO("yolo11x-seg.pt") 

# Get class names from the model automatically
class_names = model.names

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO segmentation
    results = model(frame, stream=True)

    for result in results:
        masks = result.masks
        boxes = result.boxes

        if masks is not None:
            # Draw segmentation masks
            for seg, box in zip(masks.xy, boxes):
                # Create a polygon mask
                pts = np.array(seg, np.int32)
                pts = pts.reshape((-1, 1, 2))
                color = (0, 255, 0)

                # Fill the mask area with semi-transparent color
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], color)
                frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

                # Draw bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = f"{class_names[cls]} {conf:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("YOLO11 Segmentation", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
