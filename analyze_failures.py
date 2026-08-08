"""
Generate annotated predictions on the validation set for manual failure-case review.
Run this, then open the output folder yourself and inspect misses by hand —
this step is intentionally not automated.
"""
from ultralytics import YOLO

WEIGHTS = "aerial_vehicle_detection/final_run/weights/best.pt"
VAL_IMAGES = "Aerial-Vehicles-1/valid/images"

model = YOLO(WEIGHTS)
model.predict(
    source=VAL_IMAGES,
    conf=0.25,
    save=True,
    save_txt=True,
    project="aerial_vehicle_detection",
    name="predictions",
)
