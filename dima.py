from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image

DIMA_FILES_URL = (
    "https://huggingface.co/dima806/fairface_age_image_detection/resolve/main/"
)
DIMA_MODEL_DIR = Path("models/dima")
DIMA_MODEL_FILE = DIMA_MODEL_DIR / "model.safetensors"
DIMA_CONFIG_FILE = DIMA_MODEL_DIR / "config.json"
DIMA_PROCESSOR_FILE = DIMA_MODEL_DIR / "preprocessor_config.json"


def _dima_file_url(filename: str) -> str:
    return DIMA_FILES_URL + filename + "?download=true"


def load_dima_model():
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    DIMA_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not DIMA_MODEL_FILE.exists():
        print(f"Downloading Dima806 model weights to {DIMA_MODEL_FILE}...")
        urlretrieve(_dima_file_url("model.safetensors"), DIMA_MODEL_FILE)
    if not DIMA_CONFIG_FILE.exists():
        print(f"Downloading Dima806 config to {DIMA_CONFIG_FILE}...")
        urlretrieve(_dima_file_url("config.json"), DIMA_CONFIG_FILE)
    if not DIMA_PROCESSOR_FILE.exists():
        print(f"Downloading Dima806 processor config to {DIMA_PROCESSOR_FILE}...")
        urlretrieve(_dima_file_url("preprocessor_config.json"), DIMA_PROCESSOR_FILE)

    processor = AutoImageProcessor.from_pretrained(
        str(DIMA_MODEL_DIR), local_files_only=True
    )
    model = AutoModelForImageClassification.from_pretrained(
        str(DIMA_MODEL_DIR), local_files_only=True
    )
    model.eval()
    return processor, model


def evaluate_dima(image_path: str, processor, model):
    import torch

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()

    pred_idx = max(range(len(probs)), key=lambda i: probs[i])
    pred_label = model.config.id2label.get(pred_idx, str(pred_idx))

    prediction = {
        "pred_idx": pred_idx,
        "pred_label": pred_label,
        "probabilities": {
            model.config.id2label.get(i, str(i)): round(probs[i], 3)
            for i in range(len(probs))
        },
    }
    return prediction


__all__ = ["DIMA_MODEL_DIR", "load_dima_model", "evaluate_dima"]
