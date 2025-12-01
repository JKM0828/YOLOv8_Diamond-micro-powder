from ultralytics import YOLO
import os


# Load a model

model = YOLO(r"E:\old_d\2024\_1_YOLOv8_jingangshi\ultralytics-main_jkm_light_new\ultralytics\cfg\models\v8_11_1\1210\light\yolov8n-seg-P2-PSD-5122-DW.yaml")  # build a new model from scratch
#model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)
#model = YOLO(r'D:\jkm\ultralytics-main_jkm\total_7_31\yolov8-seg.yaml').load('yolov8n.pt')  # build from YAML and transfer weights

# Use the model
model.train(data=r"E:\old_d\2024\_1_YOLOv8_jingangshi\ultralytics-main_jkm\gonggongshujuji\18_jingangshi_SHAN\coco128-seg.yaml", task="Segment",mode="train",batch=8,epochs=100,device=0)  # train the model