import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def read_results(csv_path: Path):
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    epochs = [int(r["epoch"]) for r in rows]
    return epochs, rows


def get_series(rows, key):
    return [float(r[key]) for r in rows]


def setup_style():
    try:
        plt.style.use("seaborn-v0_8")
    except Exception:
        plt.style.use("default")

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
        }
    )


def plot_losses(epochs, rows, output_dir: Path):
    loss_keys = ["box_loss", "pose_loss", "kobj_loss", "cls_loss", "dfl_loss"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    axes = axes.flatten()

    for idx, key in enumerate(loss_keys):
        ax = axes[idx]
        train_key = f"train/{key}"
        val_key = f"val/{key}"
        ax.plot(epochs, get_series(rows, train_key), label="train", linewidth=2)
        ax.plot(epochs, get_series(rows, val_key), label="val", linewidth=2)
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend()

    for j in range(len(loss_keys), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Train vs Val Losses", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = output_dir / "loss_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_metrics(epochs, rows, output_dir: Path):
    metrics = [
        ("metrics/precision(B)", "metrics/precision(P)", "precision"),
        ("metrics/recall(B)", "metrics/recall(P)", "recall"),
        ("metrics/mAP50(B)", "metrics/mAP50(P)", "mAP50"),
        ("metrics/mAP50-95(B)", "metrics/mAP50-95(P)", "mAP50-95"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()

    for ax, (bbox_key, pose_key, title) in zip(axes, metrics):
        ax.plot(epochs, get_series(rows, bbox_key), label="bbox", linewidth=2)
        ax.plot(epochs, get_series(rows, pose_key), label="pose", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel(title)
        ax.legend()

    fig.suptitle("Validation Metrics (Bbox vs Pose)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = output_dir / "metric_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot YOLOv8 training curves from results.csv")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("../runs/pose/runs/petface_posev26/yolov8n_pose/results.csv"),
        help="Path to results.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("../runs/pose/runs/petface_posev26/yolov8n_pose/figures"),
        help="Output directory for figures",
    )
    args = parser.parse_args()

    csv_path = args.csv.expanduser().resolve()
    output_dir = args.out.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_style()
    epochs, rows = read_results(csv_path)
    loss_path = plot_losses(epochs, rows, output_dir)
    metric_path = plot_metrics(epochs, rows, output_dir)

    print(f"Saved: {loss_path}")
    print(f"Saved: {metric_path}")


if __name__ == "__main__":
    main()
    from pathlib import Path
    import torch
    WEIGHTS = Path("/workspace/PoC/petface_yolov8n_pose/runs/pose/runs/petface_posev26/yolov8n_pose/weights/best.pt")
    print(torch.load(WEIGHTS).keys())
    print(torch.load(WEIGHTS)['epoch'])



