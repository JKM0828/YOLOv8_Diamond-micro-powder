from ultralytics import YOLO
import cv2
# Load a model

model = YOLO('yolov8n.pt')  # load an official model
model = YOLO(r'D:\jkm\ultralytics-main_jkm\runs\segment\yolov8n-seg\weights\best.pt')  # load a custom trained

# Predict with the model
result = model(r'D:\jkm\ultralytics-main_jkm\total_7_31\valid\images',save=True,conf=0.75)  # predict on an image
print(result)