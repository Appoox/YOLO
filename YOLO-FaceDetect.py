from ultralytics import YOLO
import cv2 as cv

# Load YOLOv8 model (you can use yolov8n.pt, yolov8s.pt, etc.)
model = YOLO("face-detect.pt")
#print(model)
# Get class names directly from the model (no need to define manually)
class_names = model.names

# Open webcam (0 = default camera)
cap = cv.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print('No camera detected, aborting')
            break

        # Run YOLO detection on the frame
        results = model(frame)
        
        #segments = results[0].plot()

        # Draw boxes and labels on the frame
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
        
               # Confidence and class id
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = f"{class_names[cls]} {conf:.2f}"
        
                # Draw rectangle and label
                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(frame, label, (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)

        # Display frame
        cv.imshow("YOLO11 Webcam", frame)

        # Press 'q' to quit
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Cleanup
    cap.release()
    cv.destroyAllWindows()
