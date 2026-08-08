# Aerial Vehicle Detection — Small-Object Fine-Tuning

Fine-tuned YOLOv8n on aerial/drone imagery to detect vehicles (bus, car, truck, van) from
overhead viewpoints, where objects are small, dense, and vary heavily in scale and occlusion.

## What was the task?
Fine-tune an object detector on aerial vehicle imagery and evaluate it honestly — per-class,
not just a single headline metric — to understand where it actually breaks down rather than
just reporting an average.

## What did the data look like?
- **Source:** Roboflow Universe, "Aerial Vehicles" (UAVDT-derived), universe.roboflow.com/uavdt/aerial-vehicles-hjarh
- **Classes:** bus, car, truck, van (4 classes)
- **Volume:** 2,000 training images (subsampled from the full set, seed=42, to keep training
  time reasonable on a free-tier GPU), 547 validation images, 1,610 test images
- **Labelling:** Pre-annotated by the dataset source — not manually labelled by me

## What did I try first that didn't work?
The baseline run used the standard YOLOv8 default resolution (imgsz=640). Given that aerial
imagery contains small, distant vehicles, I expected this resolution to be a limiting factor
for anything but the largest, most common class. I attempted a second run at imgsz=1024 to
test whether higher input resolution would help — this run did not complete cleanly on a
free-tier Colab GPU (session instability / interrupted training), so it isn't included as a
finished result here. I'm reporting the imgsz=640 run as the final result and treating
imgsz=1024 as a documented next step rather than pretending it finished.

## What were the metrics before and after?
**YOLOv8n, imgsz=640, batch=16, 40 epochs, patience=10:**

| Metric | Value |
|---|---|
| mAP50 | 0.4373 |
| mAP50-95 | 0.2904 |

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| Car | 0.703 | 0.710 | 0.740 |
| Bus | 0.586 | 0.335 | 0.407 |
| Van | 0.563 | 0.305 | 0.364 |
| Truck | 0.510 | 0.229 | 0.238 |

## Which operating point did I choose and why?
Confidence threshold of 0.25. For aerial vehicle detection, a missed vehicle is typically a
more costly error than a false positive (which downstream tracking/ROI logic can filter),
so I biased toward recall rather than the higher-precision default of 0.5.

## How was it deployed?
Ran locally via Colab notebook (T4 GPU). Not deployed to production. No inference
optimization (ONNX/TensorRT) was performed in this iteration.

## What broke, and what did I change?
The core issue is class imbalance combined with small object scale. Car instances dominate
the dataset, and the model learned that class well (mAP50 0.74). Truck and van — the rarer,
often larger-but-more-occluded classes — perform far worse (mAP50 0.24 and 0.36), with
recall around 0.23–0.31, meaning the model misses roughly 7 of every 10 trucks. This is a
data problem wearing a model problem's clothes: more truck/van examples, or class-balanced
sampling, would likely help more than further architecture tuning at this stage.

## What does the model still get wrong?
Based on the per-class results, the model's failure modes cluster in two places:
- **Truck and van detection** — the lowest-recall classes, consistent with fewer training
  examples and (for trucks especially) more visual variation in shape/size from an aerial
  viewpoint.
- **Bus recall (0.335)** is similarly weak despite bus being visually distinct — likely driven
  by low instance count in training rather than a detection-difficulty issue per se.

A full manual review of individual failure images (occlusion, motion blur, lighting,
altitude/scale) is a documented next step — see Future Work.

## Future Work
- Complete the imgsz=1024 comparison run
- Manually review individual failure-case images across categories (occlusion, motion blur,
  lighting, scale) rather than relying on aggregate per-class metrics alone
- Address truck/van class imbalance via oversampling or targeted data collection
- Export to ONNX and benchmark inference latency

## Setup
```bash
pip install ultralytics roboflow
python train.py
```
