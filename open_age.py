from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image

OPENAGE_FILES_URL = (
    "https://huggingface.co/prithivMLmods/open-age-detection/resolve/main/"
)
OPENAGE_MODEL_DIR = Path("models/open-age")
OPENAGE_MODEL_FILE = OPENAGE_MODEL_DIR / "model.safetensors"
OPENAGE_CONFIG_FILE = OPENAGE_MODEL_DIR / "config.json"
OPENAGE_PROCESSOR_FILE = OPENAGE_MODEL_DIR / "preprocessor_config.json"


def _openage_file_url(filename: str) -> str:
    return OPENAGE_FILES_URL + filename + "?download=true"


def load_openage_model():
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    OPENAGE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not OPENAGE_MODEL_FILE.exists():
        print(f"Downloading OpenAge model weights to {OPENAGE_MODEL_FILE}...")
        urlretrieve(_openage_file_url("model.safetensors"), OPENAGE_MODEL_FILE)
    if not OPENAGE_CONFIG_FILE.exists():
        print(f"Downloading OpenAge config to {OPENAGE_CONFIG_FILE}...")
        urlretrieve(_openage_file_url("config.json"), OPENAGE_CONFIG_FILE)
    if not OPENAGE_PROCESSOR_FILE.exists():
        print(f"Downloading OpenAge processor config to {OPENAGE_PROCESSOR_FILE}...")
        urlretrieve(
            _openage_file_url("preprocessor_config.json"), OPENAGE_PROCESSOR_FILE
        )

    processor = AutoImageProcessor.from_pretrained(
        str(OPENAGE_MODEL_DIR), local_files_only=True
    )
    model = AutoModelForImageClassification.from_pretrained(
        str(OPENAGE_MODEL_DIR), local_files_only=True
    )
    model.eval()
    return processor, model


id2label = {
    "0": "Child 0-12",
    "1": "Teenager 13-20",
    "2": "Adult 21-44",
    "3": "Middle Age 45-64",
    "4": "Aged 65+",
}


def evaluate_openage(image_path: str, processor, model):
    import torch

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()

    pred_idx = max(range(len(probs)), key=lambda i: probs[i])
    pred_label = id2label.get(str(pred_idx), str(pred_idx))

    prediction = {
        "pred_idx": pred_idx,
        "pred_label": pred_label,
        "probabilities": {
            id2label[str(i)]: round(probs[i], 3) for i in range(len(probs))
        },
    }
    return prediction


__all__ = ["OPENAGE_MODEL_DIR", "load_openage_model", "evaluate_openage"]
