# Age Detection Demo

This project compares a few age-detection models on the sample images in `images/`.

## UTKFace dataset

- 20k+ face images (only single face in one image)
- we use the aligned and cropped faces
- labels are embedded in each filename using this format:
  - [age]\_[gender]\_[race]\_[date&time].jpg.chip.jpg
  - [age]: integer from 0 to 116, indicating age
  - [gender]: 0 (male) or 1 (female)
  - [race]: integer from 0 to 4
    - 0: White
    - 1: Black
    - 2: Asian
    - 3: Indian
    - 4: Others (e.g., Hispanic, Latino, Middle Eastern)
  - [date&time]: yyyymmddHHMMSSFFF, indicating when the image was collected

## Download UTKFace

Use the built-in download flag from the project root:

```bash
uv run python main.py --download-utkface
```

This downloads and unpacks the dataset to `datasets/UTKFace`.

To force a fresh re-download and re-extraction:

```bash
uv run python main.py --download-utkface --force-download-utkface
```

## Models

- https://huggingface.co/dima806/fairface_age_image_detection
  - handled by: dima.py
  - ViT-based
  - trained on https://huggingface.co/datasets/nateraw/fairface
  - outputs probabilities for the defined classes
  - classes:
    - Class 0: 0-2
    - Class 1: 3-9
    - Class 2: 10-19
    - Class 3: 20-29
    - Class 4: 30-39
    - Class 5: 40-49
    - Class 6: 50-59
    - Class 7: 60-69
    - Class 8: more than 70
- https://huggingface.co/prithivMLmods/open-age-detection
  - handled by: open_age.py
  - SigLIP2-based
  - trained on https://huggingface.co/datasets/prithivMLmods/Age-Classification-Set
  - outputs probabilities for the defined classes
  - classes:
    - Class 0: Child 0-12
    - Class 1: Teenager 13-20
    - Class 2: Adult 21-44
    - Class 3: Middle Age 45-64
    - Class 4: Aged 65+

## Run

The entry point is `main.py`. Use `uv run` from the project root:

```bash
uv run python main.py
```

By default, the script runs all available model paths:

- `dima`
- `openage`
- `all`

To run a single model, pass `--model`:

```bash
uv run python main.py --model dima
uv run python main.py --model openage
```

To evaluate a specific image file instead of the bundled samples, pass `--image`:

```bash
uv run python main.py --image /path/to/image.jpg
uv run python main.py --model dima --image /path/to/image.jpg
```

If `--image` is omitted, the script evaluates the sample images in `images/`.

Evaluation CSV outputs are written to `results/`:

- `results/dima_evaluation.csv`
- `results/openage_evaluation.csv`

## Requirements

The project uses Python 3.13 and depends on `pillow`, `torch`, `torchvision`, and `transformers`.

The first run may download model files into `models/`. Network access is required if the weights are not already cached locally.
