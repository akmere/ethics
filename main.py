import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

from dataset import download_and_unpack_utkface
from dima import evaluate_dima, load_dima_model
from open_age import evaluate_openage, load_openage_model


DIMA_CLASS_COLUMNS = [
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "more than 70",
]

OPENAGE_CLASS_COLUMNS = [
    "Child 0-12",
    "Teenager 13-20",
    "Adult 21-44",
    "Middle Age 45-64",
    "Aged 65+",
]

MAX_IMAGE_WORKERS_PER_MODEL = 4
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
RESULTS_DIR = Path("results")
PROGRESS_EVERY_IMAGES = 10


def _quiet_transformers():
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()


def _existing_image_paths(csv_path: Path) -> set[str]:
    if not csv_path.is_file():
        return set()

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "image_path" not in reader.fieldnames:
            return set()
        return {row["image_path"] for row in reader if row.get("image_path")}


def _collect_images(root_dir: Path) -> list[str]:
    return [
        str(p)
        for p in sorted(root_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]


def _evaluate_models_to_csv(
    image_list: list[str],
    run_dima: bool,
    run_openage: bool,
    dima_processor,
    dima_model,
    openage_processor,
    openage_model,
    print_per_image_results: bool,
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def _evaluate_single_model_to_csv(
        model_name: str,
        csv_path: Path,
        class_columns: list[str],
        evaluator,
        processor,
        model,
    ):
        evaluated = _existing_image_paths(csv_path)
        fieldnames = ["image_path", *class_columns]

        with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if csv_path.stat().st_size == 0:
                writer.writeheader()

            pending_images = []
            for img in image_list:
                if img in evaluated:
                    continue
                else:
                    pending_images.append(img)

            total_images = len(image_list)
            already_evaluated = len(evaluated)
            already_pct = (
                (already_evaluated / total_images * 100) if total_images else 0
            )
            print(
                f"{model_name}: already evaluated {already_evaluated}/{total_images} "
                f"({already_pct:.1f}%)"
            )

            if not pending_images:
                print(f"{model_name}: nothing new to evaluate")
                return

            workers = min(MAX_IMAGE_WORKERS_PER_MODEL, len(pending_images))
            print(
                f"{model_name}: evaluating {len(pending_images)} remaining images "
                f"with {workers} worker(s)"
            )

            def _evaluate_image(img: str):
                return img, evaluator(img, processor, model)

            with ThreadPoolExecutor(max_workers=workers) as image_executor:
                for index, (img, result) in enumerate(
                    image_executor.map(_evaluate_image, pending_images),
                    start=1,
                ):
                    row = {"image_path": img}
                    for class_name in fieldnames[1:]:
                        row[class_name] = result["probabilities"].get(class_name, "")

                    writer.writerow(row)
                    csv_file.flush()
                    evaluated.add(img)
                    if print_per_image_results:
                        print(f"{model_name} Prediction:")
                        print(result)
                    elif (
                        index == len(pending_images)
                        or index % PROGRESS_EVERY_IMAGES == 0
                    ):
                        completed = already_evaluated + index
                        completed_pct = (
                            (completed / total_images * 100) if total_images else 100
                        )
                        print(
                            f"{model_name}: progress {completed}/{total_images} "
                            f"({completed_pct:.1f}%)"
                        )

            print(f"{model_name}: evaluation complete")

    jobs = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        if run_dima:
            jobs.append(
                executor.submit(
                    _evaluate_single_model_to_csv,
                    "Dima806",
                    RESULTS_DIR / "dima_evaluation.csv",
                    DIMA_CLASS_COLUMNS,
                    evaluate_dima,
                    dima_processor,
                    dima_model,
                )
            )

        if run_openage:
            jobs.append(
                executor.submit(
                    _evaluate_single_model_to_csv,
                    "OpenAge",
                    RESULTS_DIR / "openage_evaluation.csv",
                    OPENAGE_CLASS_COLUMNS,
                    evaluate_openage,
                    openage_processor,
                    openage_model,
                )
            )

        for job in jobs:
            job.result()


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

    if args.force_download_utkface and not args.download_utkface:
        args.download_utkface = True

    if args.download_utkface:
        dataset_path = download_and_unpack_utkface(
            force_download=args.force_download_utkface
        )
        print(f"UTKFace is ready at: {dataset_path}")

    _quiet_transformers()

    if args.image is not None:
        if not args.image.is_file():
            raise FileNotFoundError(f"Image not found: {args.image}")
        image_list = [str(args.image)]
    else:
        dataset_dir = Path("datasets/UTKFace")
        if not dataset_dir.is_dir() or not any(dataset_dir.iterdir()):
            print("UTKFace dataset not found locally. Downloading...")
            dataset_dir = download_and_unpack_utkface()
            print(f"UTKFace is ready at: {dataset_dir}")

        image_list = _collect_images(dataset_dir)
        if not image_list:
            print("No image files found in datasets/UTKFace. Nothing to evaluate.")
            return

    run_dima = args.model == "dima" or args.model == "all"
    run_openage = args.model == "openage" or args.model == "all"
    dima_processor, dima_model = load_dima_model() if run_dima else (None, None)
    openage_processor, openage_model = (
        load_openage_model() if run_openage else (None, None)
    )

    _evaluate_models_to_csv(
        image_list=image_list,
        run_dima=run_dima,
        run_openage=run_openage,
        dima_processor=dima_processor,
        dima_model=dima_model,
        openage_processor=openage_processor,
        openage_model=openage_model,
        print_per_image_results=args.image is not None,
    )


if __name__ == "__main__":
    main()
