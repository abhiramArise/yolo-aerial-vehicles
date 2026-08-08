"""
Fine-tune YOLOv8n on the Aerial Vehicles dataset.
Run download_data.py first.
"""
from ultralytics import YOLO

DATA_YAML = "Aerial-Vehicles-1/data.yaml"  # update path if different

model = YOLO("yolov8n.pt")
model.train(
    data=DATA_YAML,
    epochs=40,
    imgsz=640,
    batch=16,
    patience=10,
    project="aerial_vehicle_detection",
    name="final_run",
)
