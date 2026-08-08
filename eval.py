"""
Evaluate the trained model: per-class precision/recall, not just aggregate mAP.
"""
from ultralytics import YOLO

WEIGHTS = "aerial_vehicle_detection/final_run/weights/best.pt"

model = YOLO(WEIGHTS)
metrics = model.val()

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Per-class precision:", metrics.box.p)
print("Per-class recall:", metrics.box.r)
