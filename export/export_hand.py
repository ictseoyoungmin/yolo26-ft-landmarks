from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ultralytics import YOLO


@dataclass
class ExportConfig:
    weights: str
    export_format: str = "onnx"
    imgsz: int = 640
    device: Optional[str] = None
    opset: int = 17
    dynamic: bool = False
    simplify: bool = False
    half: bool = False
    int8: bool = False
    workspace: int = 4
    batch: int = 1
    output_dir: Optional[str] = None


def export_model(cfg: ExportConfig) -> None:
    weights = Path(cfg.weights).expanduser().resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    model = YOLO(str(weights))

    export_kwargs = {
        "format": cfg.export_format,
        "imgsz": cfg.imgsz,
        "device": cfg.device,
        "opset": cfg.opset,
        "dynamic": cfg.dynamic,
        "simplify": cfg.simplify,
        "half": cfg.half,
        "int8": cfg.int8,
        "workspace": cfg.workspace,
        "batch": cfg.batch,
    }

    if cfg.output_dir:
        export_kwargs["path"] = str(Path(cfg.output_dir).expanduser().resolve())

    model.export(**export_kwargs)


if __name__ == "__main__":
    # Example usage for Colab: edit paths and options below
    config = ExportConfig(
        weights="/content/weights/best.pt",
        export_format="onnx",
        imgsz=640,
        half=False,
        int8=False,
    )
    export_model(config)
