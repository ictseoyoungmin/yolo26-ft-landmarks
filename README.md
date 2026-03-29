# Pet Face YOLOv8n-Pose Fine-tuning

This project fine-tunes a pretrained YOLOv8n-pose model for dog/cat face detection with keypoints
(left eye, right eye, nose), and provides a Jupyter notebook to visualize validation predictions.

## Project layout
- `configs/petface_dataset.yaml`: YOLO dataset config (edit the `path` to your dataset root)
- `scripts/train_yolov8n_pose.py`: training entrypoint
- `notebooks/val_inference_viz.ipynb`: visualize validation predictions

## Setup
Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

or

```bash
pip install virtualenv
virtualenv .venv
source .venv/bin/activate
```


## Configure dataset
Edit `configs/petface_dataset.yaml` and set `path` to your dataset root, which should contain
`train/images`, `train/labels`, `valid/images`, `valid/labels`.

## Train

```bash
python scripts/train_yolov8n_pose.py \
  --data configs/petface_dataset.yaml \
  --epochs 100 \
  --imgsz 640 \
  --batch 16
```

## Visualize validation predictions
Open the notebook and run all cells:

```bash
jupyter notebook notebooks/val_inference_viz.ipynb
```

## Notes
- This uses `yolov8n-pose.pt` as the pretrained checkpoint.
- Adjust `imgsz`, `epochs`, and `batch` for your GPU memory.
