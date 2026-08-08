"""
Download the Aerial Vehicles dataset from Roboflow Universe.
Requires a free API key from https://roboflow.com/settings.
"""
import os
from roboflow import Roboflow

API_KEY = os.environ.get("ROBOFLOW_API_KEY")
if not API_KEY:
    raise SystemExit("Set ROBOFLOW_API_KEY environment variable first.")

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("uavdt").project("aerial-vehicles-hjarh")
dataset = project.version(1).download("yolov8")

print(f"Dataset downloaded to: {dataset.location}")
print(os.listdir(dataset.location))
