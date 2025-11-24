# app/yolo_utils.py

from ultralytics import YOLO
import numpy as np
from PIL import Image
import cv2

# Load YOLO model once (nano version - small, fast)
_model = YOLO("yolov8n.pt")


def detect_on_image(pil_img: Image.Image):
    """
    Run YOLO detection on a PIL image.
    Returns: (annotated_pil_image, summary_dict)
    summary_dict has keys: total_objects, vehicles, persons, traffic_lights
    """
    # Convert PIL -> numpy
    img = np.array(pil_img.convert("RGB"))

    # YOLO expects numpy array (H, W, 3)
    results = _model(img, verbose=False)

    # Take first result
    r = results[0]

    # Annotated image (numpy, BGR) from YOLO
    annotated = r.plot()  # BGR image

    # Count objects by class name
    names = _model.names
    counts = {"total_objects": 0, "vehicles": 0, "persons": 0, "traffic_lights": 0}

    for box in r.boxes:
        cls_id = int(box.cls)
        cls_name = names.get(cls_id, "unknown")
        counts["total_objects"] += 1
        if cls_name in ["car", "bus", "truck", "motorbike"]:
            counts["vehicles"] += 1
        if cls_name == "person":
            counts["persons"] += 1
        if cls_name in ["traffic light"]:
            counts["traffic_lights"] += 1

    # Convert BGR -> RGB -> PIL for display
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    annotated_pil = Image.fromarray(annotated_rgb)

    return annotated_pil, counts


def classify_density(vehicles: int) -> str:
    """Simple rule-based traffic density label."""
    if vehicles == 0:
        return "No traffic"
    if vehicles <= 3:
        return "Low"
    if vehicles <= 8:
        return "Medium"
    return "High"
