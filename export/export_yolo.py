import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 pose model for deployment")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights")
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "tflite", "torchscript", "openvino", "engine", "coreml"],
        help="Export format",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device id for export (e.g. 0 or cpu)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Enable dynamic shapes for ONNX export",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Simplify ONNX graph (requires onnxsim)",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export in FP16 when supported",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Enable INT8 quantization (TFLite/ONNX/OpenVINO support varies)",
    )
    parser.add_argument(
        "--workspace",
        type=int,
        default=4,
        help="TensorRT workspace size in GB (engine export)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Batch size for export",
    )
    parser.add_argument(
        "--nms",
        action="store_true",
        help="Include NMS in the exported model when supported",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Base directory for export outputs",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Subdirectory name for this export run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights = Path(args.weights).expanduser().resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    model = YOLO(str(weights))

    export_kwargs = {
        "format": args.format,
        "imgsz": args.imgsz,
        "device": args.device,
        "opset": args.opset,
        "dynamic": args.dynamic,
        "simplify": args.simplify,
        "half": args.half,
        "int8": args.int8,
        "workspace": args.workspace,
        "batch": args.batch,
        "nms": args.nms,
    }

    if args.project:
        export_kwargs["project"] = str(Path(args.project).expanduser().resolve())
    if args.name:
        export_kwargs["name"] = args.name

    model.export(**export_kwargs)

'''
# ONNX FP32
python3 export.py \
  --weights /workspace/PoC/petface_yolov8n_pose/runs/pose/runs/petface_pose/yolov8n_pose/weights/best.pt \
  --format onnx

# ONNX FP16
python3 export.py \
  --weights /workspace/PoC/petface_yolov8n_pose/runs/pose/runs/petface_pose/yolov8n_pose/weights/best.pt \
  --format onnx --half

# TFLite INT8 (캘리브레이션 요구될 수 있음)
python3 export.py \
  --weights /workspace/PoC/petface_yolov8n_pose/scripts/runs/pose/runs/26/petface_pose/26re3/weights/best.pt \
  --format tflite --int8
'''


if __name__ == "__main__":
    main()
