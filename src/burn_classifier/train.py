from pathlib import Path

from ultralytics import YOLO

from burn_classifier import DATASET_DIR, MODELS_DIR


def train(
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    model_size: str = "n",
) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data_yaml = DATASET_DIR / "data.yaml"

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset not found at {data_yaml}. Run prepare_dataset.py first.")

    model = YOLO(f"yolov8{model_size}.pt")

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(MODELS_DIR),
        name="burn_detector",
        exist_ok=True,
    )

    best_model = MODELS_DIR / "burn_detector" / "weights" / "best.pt"
    print(f"Training complete. Best model: {best_model}")
    return best_model


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model-size", choices=["n", "s", "m", "l", "x"], default="n")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_size=args.model_size,
    )


if __name__ == "__main__":
    main()
