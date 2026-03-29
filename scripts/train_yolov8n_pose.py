import argparse
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv26-pose on pet face dataset")
    parser.add_argument("--data", type=str, default='configs/petface_dataset.yaml', help="Path to dataset yaml")
    parser.add_argument("--pretrained", type=str, default="yolo26n-pose.pt", help="Pretrained checkpoint")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default='1', help="Device id, e.g. 0 or cpu")
    parser.add_argument("--project", type=str, default="runs/26/petface_pose", help="Project dir for runs")
    parser.add_argument("--name", type=str, default="26re", help="Run name")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = YOLO(args.pretrained)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
