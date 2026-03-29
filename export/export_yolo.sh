python3 export.py \
    --weights /workspace/PoC/petface_yolov8n_pose/runs/pose/runs/petface_posev26/yolov8n_pose/weights/best.pt \
    --half \
    --project ./ \
    --name yolov26n_pose_fp16 --nms \
    --format tflite