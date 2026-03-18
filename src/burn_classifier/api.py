import io
from pathlib import Path
from dataclasses import dataclass

from litestar import Litestar, get, post
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.params import Body
from litestar.response import Response
from PIL import Image
from ultralytics import YOLO

from burn_classifier import MODELS_DIR

MODEL_PATH = MODELS_DIR / "burn_detector" / "weights" / "best.pt"
model: YOLO | None = None


def get_model() -> YOLO:
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train the model first.")
        model = YOLO(str(MODEL_PATH))
    return model


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]


@dataclass
class PredictionResponse:
    detections: list[Detection]


@get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@post("/predict")
async def predict(
    data: UploadFile = Body(media_type=RequestEncodingType.MULTI_PART),
) -> PredictionResponse:
    content = await data.read()
    image = Image.open(io.BytesIO(content))

    results = get_model().predict(image, verbose=False)
    detections = []

    for result in results:
        for box in result.boxes:
            detections.append(
                Detection(
                    class_id=int(box.cls[0]),
                    class_name=result.names[int(box.cls[0])],
                    confidence=float(box.conf[0]),
                    bbox=box.xyxy[0].tolist(),
                )
            )

    return PredictionResponse(detections=detections)


@post("/predict/visualize")
async def predict_visualize(
    data: UploadFile = Body(media_type=RequestEncodingType.MULTI_PART),
) -> Response[bytes]:
    content = await data.read()
    image = Image.open(io.BytesIO(content))

    results = get_model().predict(image, verbose=False)
    annotated = results[0].plot()

    img_pil = Image.fromarray(annotated[..., ::-1])
    buffer = io.BytesIO()
    img_pil.save(buffer, format="JPEG")
    buffer.seek(0)

    return Response(
        content=buffer.read(),
        media_type="image/jpeg",
    )


app = Litestar(route_handlers=[health, predict, predict_visualize])


def main() -> None:
    import uvicorn
    uvicorn.run("burn_classifier.api:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
