from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image

SHARRIS_MODEL_URL = "https://huggingface.co/Sharris/age-detection-resnet50-model/resolve/main/best_model.h5?download=true"
SHARRIS_MODEL_PATH = Path("models/sharris/best_model.h5")
INPUT_SIZE = (256, 256)


def load_sharris_model(model_path: Path = SHARRIS_MODEL_PATH):
    import tensorflow as tf

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        print(f"Downloading Sharris model to {model_path}...")
        urlretrieve(SHARRIS_MODEL_URL, model_path)

    model = tf.keras.models.load_model(model_path, compile=False)
    return model


def evaluate_sharris(image_path: str, model):
    image = Image.open(image_path).resize(INPUT_SIZE)

    if image.mode != "RGB":
        image = image.convert("RGB")

    image = image.resize(INPUT_SIZE)
    arr = np.array(image).astype(np.float32)
    # Use same normalization as training: [0,1] range instead of ResNet50 preprocessing.
    arr = arr / 255.0
    arr = np.expand_dims(arr, 0)

    pred = model.predict(arr)[0]
    if hasattr(pred, "__len__"):
        pred = float(np.asarray(pred).squeeze())
    else:
        pred = float(pred)
    raw_output = float(pred)

    if 40 <= pred <= 60:
        corrected_age = pred * 0.9 - 2
    elif pred > 60:
        corrected_age = pred * 0.95 - 1
    else:
        corrected_age = pred

    corrected_age = max(1, min(100, corrected_age))
    predicted_age = round(corrected_age, 1)

    print(f"[Sharris] Predicted age for '{image_path}': {predicted_age:.2f}")

    return predicted_age, raw_output


__all__ = ["SHARRIS_MODEL_PATH", "load_sharris_model", "evaluate_sharris"]
