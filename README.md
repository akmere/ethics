# Age Detection Demo

This project compares a few age-detection models on the sample images in `images/`.

## Run

The entry point is `main.py`. Use `uv run` from the project root:

```bash
uv run python main.py
```

By default, the script runs all available model paths:

- `dima`
- `prithiv`
- `openage`
- `all`

To run a single model, pass `--model`:

```bash
uv run python main.py --model dima
uv run python main.py --model prithiv
uv run python main.py --model openage
```

To evaluate a specific image file instead of the bundled samples, pass `--image`:

```bash
uv run python main.py --image /path/to/image.jpg
uv run python main.py --model dima --image /path/to/image.jpg
```

If `--image` is omitted, the script evaluates the sample images in `images/`.

## Requirements

The project uses Python 3.13 and depends on `keras`, `numpy`, `pillow`, `tensorflow`, `torch`, `torchvision`, and `transformers`.

The first run may download model files into `models/`. Network access is required if the weights are not already cached locally.

## Models

- https://huggingface.co/dima806/fairface_age_image_detection
  - ViT-based
  - trained on https://huggingface.co/datasets/nateraw/fairface
- https://huggingface.co/prithivMLmods/facial-age-detection
  - SigLIP2-based
  - trained on https://huggingface.co/datasets/prithivMLmods/Face-Age-10K
- https://huggingface.co/prithivMLmods/open-age-detection
  - SigLIP2-based
  - trained on https://huggingface.co/datasets/prithivMLmods/Age-Classification-Set
