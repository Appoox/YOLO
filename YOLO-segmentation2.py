import time
import cv2 as cv
from ultralytics import YOLO

model = YOLO('yolo11x-seg.pt')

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
        #end = time.perf_counter()
        segments = results[0].plot()
        #cv.putText(segments, f'FPS: {fps(start, end)}', (10, 30),
        #           cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv.imshow('Image Segmentation', segments)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break


finally:
    cap.release()
    cv.destroyAllWindows()
