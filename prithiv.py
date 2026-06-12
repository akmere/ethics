from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image

PRITHIV_FILES_URL = (
    "https://huggingface.co/prithivMLmods/facial-age-detection/resolve/main/"
)
PRITHIV_MODEL_DIR = Path("models/prithiv")
PRITHIV_MODEL_FILE = PRITHIV_MODEL_DIR / "model.safetensors"
PRITHIV_CONFIG_FILE = PRITHIV_MODEL_DIR / "config.json"
PRITHIV_PROCESSOR_FILE = PRITHIV_MODEL_DIR / "preprocessor_config.json"


def _prithiv_file_url(filename: str) -> str:
    return PRITHIV_FILES_URL + filename + "?download=true"


def load_prithiv_model():
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    PRITHIV_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not PRITHIV_MODEL_FILE.exists():
        print(f"Downloading Prithiv model weights to {PRITHIV_MODEL_FILE}...")
        urlretrieve(_prithiv_file_url("model.safetensors"), PRITHIV_MODEL_FILE)
    if not PRITHIV_CONFIG_FILE.exists():
        print(f"Downloading Prithiv config to {PRITHIV_CONFIG_FILE}...")
        urlretrieve(_prithiv_file_url("config.json"), PRITHIV_CONFIG_FILE)
    if not PRITHIV_PROCESSOR_FILE.exists():
        print(f"Downloading Prithiv processor config to {PRITHIV_PROCESSOR_FILE}...")
        urlretrieve(
            _prithiv_file_url("preprocessor_config.json"), PRITHIV_PROCESSOR_FILE
        )

    processor = AutoImageProcessor.from_pretrained(
        str(PRITHIV_MODEL_DIR), local_files_only=True
    )
    model = AutoModelForImageClassification.from_pretrained(
        str(PRITHIV_MODEL_DIR), local_files_only=True
    )
    model.eval()
    return processor, model


id2label = {
    "0": "age 01-10",
    "1": "age 11-20",
    "2": "age 21-30",
    "3": "age 31-40",
    "4": "age 41-55",
    "5": "age 56-65",
    "6": "age 66-80",
    "7": "age 80 +",
}


def evaluate_prithiv(image_path: str, processor, model):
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


__all__ = ["PRITHIV_MODEL_DIR", "load_prithiv_model", "evaluate_prithiv"]
