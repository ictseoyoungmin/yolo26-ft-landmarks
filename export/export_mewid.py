import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModel, modeling_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MiewID model")
    parser.add_argument(
        "--model-id",
        type=str,
        default="conservationxlabs/miewid-msv3",
        help="Hugging Face model id",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Transformers cache dir",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "tflite"],
        help="Export format",
    )
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 model (ONNX) or request FP16 TFLite hint",
    )
    precision_group.add_argument(
        "--int8",
        action="store_true",
        help="Export INT8 model (ONNX quantized or TFLite integer quantized)",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=440,
        help="Input image size",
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
        help="Enable dynamic axes for ONNX export",
    )
    parser.add_argument(
        "--quant-type",
        type=str,
        default="per-channel",
        choices=["per-channel", "per-tensor"],
        help="TFLite int8 quantization type (onnx2tf)",
    )
    parser.add_argument(
        "--quant-mean",
        type=float,
        default=0.0,
        help="TFLite int8 quantization mean (onnx2tf)",
    )
    parser.add_argument(
        "--quant-std",
        type=float,
        default=1.0,
        help="TFLite int8 quantization std (onnx2tf)",
    )
    parser.add_argument(
        "--input-quant-dtype",
        type=str,
        default="int8",
        choices=["int8", "uint8", "float32"],
        help="TFLite int8 input quant dtype (onnx2tf)",
    )
    parser.add_argument(
        "--output-quant-dtype",
        type=str,
        default="int8",
        choices=["int8", "uint8", "float32"],
        help="TFLite int8 output quant dtype (onnx2tf)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory (default: ./weights next to this script)",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default="miewid_ms_v3",
        help="Base filename for exported model",
    )
    return parser.parse_args()


def export_miewid_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    input_size: int,
    opset: int,
    dynamic: bool,
    half: bool,
) -> None:
    class _ExportWrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.m(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            return torch.flatten(out, 1)

    wrapper = _ExportWrapper(model.eval().cpu())
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    if half:
        wrapper = wrapper.half()
        dummy = dummy.half()

    dynamic_axes = {"images": {0: "batch"}, "embeddings": {0: "batch"}} if dynamic else None

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["embeddings"],
        opset_version=opset,
        dynamic_axes=dynamic_axes,
    )


def quantize_onnx_int8(onnx_path: Path, out_path: Path) -> Path:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except Exception as exc:
        raise RuntimeError("onnxruntime.quantization not available for INT8 export.") from exc

    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(out_path),
        weight_type=QuantType.QInt8,
    )
    return out_path


def convert_onnx_to_tflite(
    onnx_path: Path,
    outdir: Path,
    filename: str,
    int8: bool,
    quant_type: str,
    quant_mean: float,
    quant_std: float,
    input_quant_dtype: str,
    output_quant_dtype: str,
    enable_fp16: bool,
) -> Path:
    try:
        import onnx2tf  # noqa: F401
    except Exception:
        if shutil.which("onnx2tf") is None:
            raise RuntimeError(
                "onnx2tf not available. Install onnx2tf (module or CLI) to enable TFLite export."
            )

    cmd = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        str(onnx_path),
        "-o",
        str(outdir),
    ]
    if int8:
        cmd += [
            "--output_integer_quantized_tflite",
            "--quant_type",
            quant_type,
            "--quant_norm_mean",
            str(quant_mean),
            "--quant_norm_std",
            str(quant_std),
            "--input_quant_dtype",
            input_quant_dtype,
            "--output_quant_dtype",
            output_quant_dtype,
        ]
    if enable_fp16:
        cmd += ["--enable_accumulation_type_float16"]

    subprocess.check_call(cmd)

    candidates = sorted(outdir.glob("*.tflite"))
    if not candidates:
        raise RuntimeError("No .tflite produced. Check your onnx2tf conversion settings.")

    tflite_path = outdir / f"{filename}.tflite"
    tflite_path.write_bytes(candidates[0].read_bytes())
    return tflite_path


def main() -> None:
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else script_dir / "weights"
    outdir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    if not hasattr(modeling_utils.PreTrainedModel, "all_tied_weights_keys"):
        # Backward-compat workaround for older transformers with newer custom models.
        modeling_utils.PreTrainedModel.all_tied_weights_keys = {}
    model = AutoModel.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        cache_dir=str(cache_dir) if cache_dir else None,
    )

    if args.format == "onnx":
        base_name = args.filename
        if args.half:
            base_name = f"{base_name}_fp16"
        onnx_path = outdir / f"{base_name}.onnx"
    else:
        onnx_path = outdir / f"{args.filename}.onnx"
    try:
        export_miewid_onnx(
            model,
            onnx_path,
            args.input_size,
            args.opset,
            args.dynamic,
            args.half if args.format == "onnx" else False,
        )
    except Exception as exc:
        if args.dynamic:
            print("ONNX export with dynamic axes failed, retrying without dynamic axes...")
            print("Error:", exc)
            export_miewid_onnx(
                model,
                onnx_path,
                args.input_size,
                args.opset,
                False,
                args.half if args.format == "onnx" else False,
            )
        else:
            raise

    print(f"ONNX exported: {onnx_path}")

    if args.format == "onnx" and args.int8:
        int8_path = outdir / f"{args.filename}_int8.onnx"
        quantize_onnx_int8(onnx_path, int8_path)
        print(f"ONNX INT8 exported: {int8_path}")

    if args.format == "tflite":
        tflite_name = args.filename
        if args.half:
            tflite_name = f"{tflite_name}_fp16"
        if args.int8:
            tflite_name = f"{tflite_name}_int8"
        tflite_path = convert_onnx_to_tflite(
            onnx_path,
            outdir,
            tflite_name,
            int8=args.int8,
            quant_type=args.quant_type,
            quant_mean=args.quant_mean,
            quant_std=args.quant_std,
            input_quant_dtype=args.input_quant_dtype,
            output_quant_dtype=args.output_quant_dtype,
            enable_fp16=args.half,
        )
        print(f"TFLite exported: {tflite_path}")


if __name__ == "__main__":
    main()
