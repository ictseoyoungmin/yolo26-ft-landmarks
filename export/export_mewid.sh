# ONNX FP32
# python3 /workspace/PoC/petface_yolov8n_pose/export/export_mewid.py

# ONNX FP16
# python3 /workspace/PoC/petface_yolov8n_pose/export/export_mewid.py --half

# ONNX INT8 (dynamic quantization)
# python3 /workspace/PoC/petface_yolov8n_pose/export/export_mewid.py --int8

# ONNX FP32 (dynamic axes)
# python3 /workspace/PoC/petface_yolov8n_pose/export/export_mewid.py --dynamic

# TFLite FP32 (onnx2tf 설치 필요)
# python3 /workspace/PoC/petface_yolov8n_pose/export/export_mewid.py --format tflite

# TFLite FP16 hint (onnx2tf)
python3 /workspace/PoC/petface_yolov8n_pose/export/export_mewid.py --format tflite --half

# TFLite INT8 (onnx2tf)
# python3 /workspace/PoC/petface_yolov8n_pose/export/export_mewid.py --format tflite --int8
