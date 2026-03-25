from __future__ import annotations

from pathlib import Path

import cv2
from ultralytics import YOLO


MODEL_PATH = Path("best (2).pt")
INPUT_DIR = Path("Input")
OUTPUT_DIR = Path("output")
#PREDICT_CACHE_DIR = Path("/tmp/indian_gaur_predict_cache")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CONFIDENCE_THRESHOLD = 0.9
IOU_THRESHOLD = 0.3
IMAGE_SIZE = 640
MAX_DETECTIONS = 100
DEVICE = None


def resolve_directory(path: Path, label: str) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} directory not found: {path}")
    return path


def collect_images(input_dir: Path) -> list[Path]:
    images = sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"No images found inside {input_dir}")
    return images


def run_prediction(model: YOLO, image_path: Path):
    return model.predict(
        source=str(image_path),
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        max_det=MAX_DETECTIONS,
        device=DEVICE,
        project=str(PREDICT_CACHE_DIR),
        name="predict",
        exist_ok=True,
        save=False,
        verbose=False,
    )[0]


def count_detections(result) -> int:
    boxes = result.boxes
    if boxes is None:
        return 0
    return len(boxes)


def write_annotated_image(result, image_path: Path, input_dir: Path, output_dir: Path) -> Path:
    annotated_image = result.plot()
    relative_path = image_path.relative_to(input_dir)
    output_image_path = output_dir / relative_path
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_image_path), annotated_image)
    return output_image_path


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    input_dir = resolve_directory(INPUT_DIR, "Input")
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))
    images = collect_images(input_dir)

    for image_path in images:
        result = run_prediction(model, image_path)
        output_image_path = write_annotated_image(result, image_path, input_dir, output_dir)
        relative_path = image_path.relative_to(input_dir)
        detections = count_detections(result)
        print(f"{relative_path}: {detections} detections -> {output_image_path}")

    print(f"\nProcessed {len(images)} image(s).")
    print(f"Annotated images saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
