import argparse
from pathlib import Path

from dima import evaluate_dima, load_dima_model
from prithiv import evaluate_prithiv, load_prithiv_model
from open_age import evaluate_openage, load_openage_model


def _quiet_transformers():
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["dima", "prithiv", "openage", "all"],
        default="all",
        help="Which model path to evaluate.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Optional path to a single image to evaluate instead of the sample set.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    _quiet_transformers()

    if args.image is not None:
        if not args.image.is_file():
            raise FileNotFoundError(f"Image not found: {args.image}")
        image_list = [str(args.image)]
    else:
        image_list = [
            "images/sportsman.png",
            "images/girl.png",
            "images/child2.jpg",
            "images/woman.jpg",
        ]

    run_dima = args.model == "dima" or args.model == "all"
    run_prithiv = args.model == "prithiv" or args.model == "all"
    run_openage = args.model == "openage" or args.model == "all"
    dima_processor, dima_model = load_dima_model() if run_dima else (None, None)
    prithiv_processor, prithiv_model = (
        load_prithiv_model() if run_prithiv else (None, None)
    )
    openage_processor, openage_model = (
        load_openage_model() if run_openage else (None, None)
    )

    for img in image_list:
        print(f"\n{'=' * 60}\nEvaluating: {img}\n{'=' * 60}")
        if run_dima:
            dima_result = evaluate_dima(img, dima_processor, dima_model)
            print("Dima806 Prediction:")
            print(dima_result)
        if run_prithiv:
            prithiv_result = evaluate_prithiv(img, prithiv_processor, prithiv_model)
            print("Prithiv Prediction:")
            print(prithiv_result)
        if run_openage:
            openage_result = evaluate_openage(img, openage_processor, openage_model)
            print("OpenAge Prediction:")
            print(openage_result)


if __name__ == "__main__":
    main()
