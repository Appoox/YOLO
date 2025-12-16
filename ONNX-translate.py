import torch.onnx
from ultralytics import YOLO

model = YOLO("/home/appu/face-detect.pt")
model.export(format="onnx")  
