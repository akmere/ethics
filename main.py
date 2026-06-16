import argparse
from pathlib import Path

from dataset import download_and_unpack_utkface
from dima import evaluate_dima, load_dima_model
from open_age import evaluate_openage, load_openage_model


def _quiet_transformers():
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["dima", "openage", "all"],
        default="all",
        help="Which model path to evaluate.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Optional path to a single image to eval   uate instead of the sample set.",
    )
    parser.add_argument(
        "--download-utkface",
        action="store_true",
        help="Download and unpack UTKFace to datasets/UTKFace before running.",
    )
    parser.add_argument(
        "--force-download-utkface",
        action="store_true",
        help="Force re-download and re-extraction of the UTKFace dataset.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.download_utkface:
        dataset_path = download_and_unpack_utkface(
            force_download=args.force_download_utkface
        )
        print(f"UTKFace is ready at: {dataset_path}")
        if args.image is None:
            return

    _quiet_transformers()

    if args.image is not None:
        if not args.image.is_file():
            raise FileNotFoundError(f"Image not found: {args.image}")
        image_list = [str(args.image)]
    else:
        images_dir = Path("images")
        if not images_dir.is_dir():
            print("No images directory found at images/. Nothing to evaluate.")
            return

        candidates = [
            p
            for p in images_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        ]

        if not candidates:
            print("No image files found in images/. Nothing to evaluate.")
            return

        image_list = [str(p) for p in sorted(candidates)]

    run_dima = args.model == "dima" or args.model == "all"
    run_openage = args.model == "openage" or args.model == "all"
    dima_processor, dima_model = load_dima_model() if run_dima else (None, None)
    openage_processor, openage_model = (
        load_openage_model() if run_openage else (None, None)
    )

    for img in image_list:
        print(f"\n{'=' * 60}\nEvaluating: {img}\n{'=' * 60}")
        if run_dima:
            dima_result = evaluate_dima(img, dima_processor, dima_model)
            print("Dima806 Prediction:")
            print(dima_result)
        if run_openage:
            openage_result = evaluate_openage(img, openage_processor, openage_model)
            print("OpenAge Prediction:")
            print(openage_result)


if __name__ == "__main__":
    main()
