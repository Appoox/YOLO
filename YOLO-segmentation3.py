import time
import cv2 as cv
from ultralytics import YOLO

model = YOLO('yolo11x-seg.pt')

# Get class names directly from the model (no need to define manually)
class_names = model.names

cap = cv.VideoCapture(0)


def fps(start, end):
    return int(1//(end-start))


try:
    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret:
            print('No camera detected, aborting')
            break

        #start = time.perf_counter()

        results = model(frame)
        #print(results)


        #end = time.perf_counter()
        #segments = results[0].plot()
        #cv.putText(segments, f'FPS: {fps(start, end)}', (10, 30),
        #           cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        for result in results:
            boxes = result.boxes
            masks = result.masks
            #print(masks)
            for box in boxes:
                # Bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                #print(int, box.xyxy[0])

               # Confidence and class idint,
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = f"{class_names[cls]} {conf:.2f}"
        
                ## Draw rectangle and label
                #cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(frame, label, (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                #print(result)

                #For Masks
                mask_array = masks.data.cpu().numpy()  # shape [N, h, w]
                for i, mask in enumerate(mask_array):
                    
                    #cls = int(boxes.cls[i])
                    #conf = float(boxes.conf[i])
                    #label = f"{class_names[cls]} {conf:.2f}"

                    # Color for mask
                    color = (0, 255, 0)

                    # Resize mask to match frame size
                    mask = cv.resize(mask, (frame.shape[1], frame.shape[0]))
                    mask = (mask > 0.5).astype('uint8')  # binary mask

                    # Overlay mask with transparency
                    colored_mask = cv.merge([mask * color[0],
                                             mask * color[1],
                                             mask * color[2]]).astype('uint8')
                    frame = cv.addWeighted(frame, 1, colored_mask, 0.1, 0)

        cv.imshow('Mask', mask_array[0])
        cv.imshow('Image Segmentation', frame)

        print(masks.data[0])

        if cv.waitKey(1) & 0xFF == ord('q'):
            break




finally:
    cap.release()
    cv.destroyAllWindows()
