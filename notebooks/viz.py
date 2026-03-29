from pathlib import Path
import random
import yaml
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Update these paths if your project layout differs
DATA_YAML = Path("/workspace/PoC/petface_yolov8n_pose/configs/petface_dataset.yaml")
WEIGHTS = Path("/workspace/PoC/petface_yolov8n_pose/runs/pose/runs/petface_posev26/yolov8n_pose/weights/best.pt")
NUM_SAMPLES = 6
CONF = 0.25

with DATA_YAML.open() as f:
    data = yaml.safe_load(f)

root = Path(data["path"])
val_images_dir = root / data["val"]

image_paths = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
    image_paths.extend(val_images_dir.glob(ext))

if not image_paths:
    raise FileNotFoundError(f"No validation images found in {val_images_dir}")

names = data.get("names", {})
def name_for(cls_id: int) -> str:
    return names.get(int(cls_id), str(int(cls_id)))
model = YOLO(str(WEIGHTS))
samples = random.sample(image_paths, min(NUM_SAMPLES, len(image_paths)))

def draw_predictions(img_bgr, result):
    if result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        for box, cls_id in zip(boxes, classes):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = name_for(int(cls_id))
            cv2.putText(img_bgr, label, (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    if result.keypoints is not None:
        kpts = result.keypoints.xy.cpu().numpy()
        for kp_set in kpts:
            for x, y in kp_set:
                cv2.circle(img_bgr, (int(x), int(y)), 3, (255, 0, 0), -1)

    return img_bgr

fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 4))
if len(samples) == 1:
    axes = [axes]

for ax, img_path in zip(axes, samples):
    results = model(str(img_path), conf=CONF)
    result = results[0]
    img = cv2.imread(str(img_path))
    img = draw_predictions(img, result)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax.imshow(img_rgb)
    ax.set_title(img_path.name)
    ax.axis('off')

plt.tight_layout()
plt.savefig("predictions.png")
