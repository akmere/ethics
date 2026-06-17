# code for analysing results of dima and open-age models
# results/dima_evaluation.csv has columns: image_path,0-2,3-9,10-19,20-29,30-39,40-49,50-59,60-69,more than 70
# results/opeanage_evaluation.csv has columns: image_path,Child 0-12,Teenager 13-20,Adult 21-44,Middle Age 45-64,Aged 65+
# each image in a image_path has a format like: [age]\[gender]\[race]\[date&time].jpg.chip.jpg
# [age]: integer from 0 to 116, [gender]: 0 (male) or 1 (female), [race]: integer from 0 to 4 (0: White, 1: Black, 2: Asian, 3: Indian, 4: Others), [date&time]: yyyymmddHHMMSSFFF

# techniques to use:
# 1st Category - Fairness Metrics Evaluation
# a) FNR parity across groups
# b) FPR parity across groups
# c) accuracy parity across groups
# d) TPR parity (equal opportunity) across groups
# e) equalized odds (TPR and FPR equal)
# f) check of tradeoff between fairness and accuracy
# 2nd Category - Bias Detection and Subgroup Analysis
# a) Compute separate accuracy and MAE for each gender, race, and age group
# b) Extend analysis beyond single demographics (e.g., not just gender OR age, but gender AND age)
# c) Confusion matrices by subgroup
# d) Error over/underestimation analysis; compute mean signed error (true age minus predicted age) by demographic group
# e) Calibration by subgroup; check whether the model’s confidence scores are reliable for each demographic group e.g. verify that when the model predicts age bracket X with 70% confidence, it is correct roughly 70% of the time for each demographic
# f) Robustness checks across demographic groups (to perturbations of images; Apply small, controlled perturbations to images (e.g., brightness, contrast,slight rotations) and re-evaluate predictions

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Searchable requirement markers:
# 1a/1b/1c/1d/1e: fairness_parity
# 1f: fairness_accuracy_tradeoff
# 2a/2d: subgroup_regression_metrics
# 2b: run_analysis_for_model subgroup_sets with intersectional attributes
# 2c: subgroup_confusion
# 2e: subgroup_calibration
# 2f: _run_robustness and _aggregate_robustness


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

GENDER_MAP = {0: "male", 1: "female"}
RACE_MAP = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}

GROUP_DISPLAY_ORDER = {
    "gender": ["female", "male"],
    "race": ["White", "Black", "Asian", "Indian", "Others"],
}

COMMON_AGE_GROUPS = [
    (0, 12, "0-12"),
    (13, 20, "13-20"),
    (21, 44, "21-44"),
    (45, 64, "45-64"),
    (65, 116, "65+"),
]


@dataclass(frozen=True)
class AgeInterval:
    label: str
    min_age: int
    max_age: int

    @property
    def midpoint(self) -> float:
        return (self.min_age + self.max_age) / 2.0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    csv_path: Path
    class_columns: list[str]
    intervals: dict[str, AgeInterval]


@dataclass
class PredictionRecord:
    image_path: str
    true_age: int
    gender: str
    race: str
    age_group: str
    true_label: str
    pred_label: str
    confidence: float
    pred_age: float
    is_correct: bool
    abs_error: float
    signed_error: float


def _dima_intervals() -> dict[str, AgeInterval]:
    return {
        "0-2": AgeInterval("0-2", 0, 2),
        "3-9": AgeInterval("3-9", 3, 9),
        "10-19": AgeInterval("10-19", 10, 19),
        "20-29": AgeInterval("20-29", 20, 29),
        "30-39": AgeInterval("30-39", 30, 39),
        "40-49": AgeInterval("40-49", 40, 49),
        "50-59": AgeInterval("50-59", 50, 59),
        "60-69": AgeInterval("60-69", 60, 69),
        "more than 70": AgeInterval("more than 70", 70, 116),
    }


def _openage_intervals() -> dict[str, AgeInterval]:
    return {
        "Child 0-12": AgeInterval("Child 0-12", 0, 12),
        "Teenager 13-20": AgeInterval("Teenager 13-20", 13, 20),
        "Adult 21-44": AgeInterval("Adult 21-44", 21, 44),
        "Middle Age 45-64": AgeInterval("Middle Age 45-64", 45, 64),
        "Aged 65+": AgeInterval("Aged 65+", 65, 116),
    }


def _build_specs(dima_csv: Path, openage_csv: Path) -> list[ModelSpec]:
    return [
        ModelSpec(
            name="dima",
            csv_path=dima_csv,
            class_columns=DIMA_CLASS_COLUMNS,
            intervals=_dima_intervals(),
        ),
        ModelSpec(
            name="openage",
            csv_path=openage_csv,
            class_columns=OPENAGE_CLASS_COLUMNS,
            intervals=_openage_intervals(),
        ),
    ]


def _safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_utkface_metadata(image_path: str):
    name = Path(image_path).name
    parts = name.split("_")
    if len(parts) < 4:
        return None

    try:
        age = int(parts[0])
        gender_code = int(parts[1])
        race_code = int(parts[2])
    except ValueError:
        return None

    if age < 0 or age > 116:
        return None

    gender = GENDER_MAP.get(gender_code, f"unknown_{gender_code}")
    race = RACE_MAP.get(race_code, f"unknown_{race_code}")
    age_group = _common_age_group(age)
    return age, gender, race, age_group


def _common_age_group(age: int) -> str:
    for start, end, label in COMMON_AGE_GROUPS:
        if start <= age <= end:
            return label
    return "unknown"


def _find_true_label(age: int, intervals: dict[str, AgeInterval]) -> str:
    for label, interval in intervals.items():
        if interval.min_age <= age <= interval.max_age:
            return label
    raise ValueError(f"Age {age} did not match any class interval")


def _argmax_prob(class_columns: list[str], row: dict[str, str]):
    probs = [(label, _safe_float(row.get(label, "0"))) for label in class_columns]
    pred_label, pred_prob = max(probs, key=lambda x: x[1])
    return pred_label, pred_prob


def load_prediction_records(spec: ModelSpec) -> list[PredictionRecord]:
    records: list[PredictionRecord] = []
    skipped = 0

    with spec.csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_path = row.get("image_path", "")
            if not image_path:
                skipped += 1
                continue

            meta = _parse_utkface_metadata(image_path)
            if meta is None:
                skipped += 1
                continue

            true_age, gender, race, age_group = meta
            true_label = _find_true_label(true_age, spec.intervals)
            pred_label, confidence = _argmax_prob(spec.class_columns, row)

            pred_interval = spec.intervals[pred_label]
            pred_age = pred_interval.midpoint
            is_correct = pred_label == true_label
            abs_error = abs(pred_age - true_age)
            signed_error = true_age - pred_age

            record = PredictionRecord(
                image_path=image_path,
                true_age=true_age,
                gender=gender,
                race=race,
                age_group=age_group,
                true_label=true_label,
                pred_label=pred_label,
                confidence=confidence,
                pred_age=pred_age,
                is_correct=is_correct,
                abs_error=abs_error,
                signed_error=signed_error,
            )
            records.append(record)

    if skipped > 0:
        print(f"[{spec.name}] skipped {skipped} rows that could not be parsed")
    return records


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def _nanmax_minus_nanmin(values: list[float]) -> float:
    filtered = [v for v in values if not math.isnan(v)]
    if not filtered:
        return float("nan")
    return max(filtered) - min(filtered)


def _nanmean(values: list[float]) -> float:
    filtered = [v for v in values if not math.isnan(v)]
    if not filtered:
        return float("nan")
    return sum(filtered) / len(filtered)


def _group_key(record: PredictionRecord, attributes: tuple[str, ...]) -> str:
    return "|".join(str(getattr(record, attr)) for attr in attributes)


def subgroup_regression_metrics(
    records: list[PredictionRecord],
    attributes: tuple[str, ...],
    class_labels: list[str],
) -> list[dict[str, float | str | int]]:
    # 2a + 2d: subgroup metrics by demographic group.
    # Keep subgroup accuracy consistent with fairness parity by using macro OVR binary accuracy.
    grouped: dict[str, list[PredictionRecord]] = defaultdict(list)
    for rec in records:
        grouped[_group_key(rec, attributes)].append(rec)

    rows: list[dict[str, float | str | int]] = []
    for group_name, group_records in sorted(grouped.items()):
        n = len(group_records)
        multiclass_acc = sum(r.is_correct for r in group_records) / n

        per_class_acc: list[float] = []
        for class_label in class_labels:
            tp = sum(
                r.true_label == class_label and r.pred_label == class_label
                for r in group_records
            )
            tn = sum(
                r.true_label != class_label and r.pred_label != class_label
                for r in group_records
            )
            fp = sum(
                r.true_label != class_label and r.pred_label == class_label
                for r in group_records
            )
            fn = sum(
                r.true_label == class_label and r.pred_label != class_label
                for r in group_records
            )
            per_class_acc.append(_rate(tp + tn, tp + tn + fp + fn))

        acc = _nanmean(per_class_acc)
        mae = sum(r.abs_error for r in group_records) / n
        signed = sum(r.signed_error for r in group_records) / n
        row: dict[str, float | str | int] = {
            "grouping": "+".join(attributes),
            "group": group_name,
            "n": n,
            "accuracy": acc,
            "multiclass_accuracy": multiclass_acc,
            "mae": mae,
            "mean_signed_error": signed,
        }
        rows.append(row)
    return rows


def subgroup_confusion(
    records: list[PredictionRecord],
    attributes: tuple[str, ...],
    class_columns: list[str],
) -> list[dict[str, str | int]]:
    # 2c: confusion matrices by subgroup.
    grouped_counts: dict[str, dict[tuple[str, str], int]] = defaultdict(
        lambda: defaultdict(int)
    )

    for rec in records:
        key = _group_key(rec, attributes)
        grouped_counts[key][(rec.true_label, rec.pred_label)] += 1

    rows: list[dict[str, str | int]] = []
    for group_name, counts in sorted(grouped_counts.items()):
        for true_label in class_columns:
            for pred_label in class_columns:
                rows.append(
                    {
                        "grouping": "+".join(attributes),
                        "group": group_name,
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "count": counts.get((true_label, pred_label), 0),
                    }
                )
    return rows


def overall_confusion(
    records: list[PredictionRecord],
    class_columns: list[str],
) -> list[dict[str, str | int]]:
    """Compute one model-level confusion matrix across all samples."""
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for rec in records:
        counts[(rec.true_label, rec.pred_label)] += 1

    rows: list[dict[str, str | int]] = []
    for true_label in class_columns:
        for pred_label in class_columns:
            rows.append(
                {
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "count": counts.get((true_label, pred_label), 0),
                }
            )
    return rows


def subgroup_calibration(
    records: list[PredictionRecord],
    attributes: tuple[str, ...],
    bins: int = 10,
) -> list[dict[str, float | str | int]]:
    # 2e: subgroup calibration + expected calibration error (ECE).
    grouped: dict[str, list[PredictionRecord]] = defaultdict(list)
    for rec in records:
        grouped[_group_key(rec, attributes)].append(rec)

    rows: list[dict[str, float | str | int]] = []
    for group_name, group_records in sorted(grouped.items()):
        n = len(group_records)
        if n == 0:
            continue

        ece = 0.0
        for bin_index in range(bins):
            lower = bin_index / bins
            upper = (bin_index + 1) / bins
            if bin_index == bins - 1:
                in_bin = [r for r in group_records if lower <= r.confidence <= upper]
            else:
                in_bin = [r for r in group_records if lower <= r.confidence < upper]

            if not in_bin:
                continue

            bin_acc = sum(r.is_correct for r in in_bin) / len(in_bin)
            bin_conf = sum(r.confidence for r in in_bin) / len(in_bin)
            ece += abs(bin_acc - bin_conf) * (len(in_bin) / n)

            rows.append(
                {
                    "grouping": "+".join(attributes),
                    "group": group_name,
                    "bin": bin_index,
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "bin_n": len(in_bin),
                    "bin_accuracy": bin_acc,
                    "bin_mean_confidence": bin_conf,
                    "ece": float("nan"),
                }
            )

        rows.append(
            {
                "grouping": "+".join(attributes),
                "group": group_name,
                "bin": -1,
                "bin_lower": 0.0,
                "bin_upper": 1.0,
                "bin_n": n,
                "bin_accuracy": sum(r.is_correct for r in group_records) / n,
                "bin_mean_confidence": sum(r.confidence for r in group_records) / n,
                "ece": ece,
            }
        )

    return rows


def fairness_parity(
    records: list[PredictionRecord],
    attributes: tuple[str, ...],
    class_labels: list[str],
) -> tuple[list[dict[str, float | str | int]], dict[str, float]]:
    # 1a/1b/1c/1d/1e: macro one-vs-rest FNR, FPR, accuracy, TPR parity and EO gap.
    grouped: dict[str, list[PredictionRecord]] = defaultdict(list)
    for rec in records:
        grouped[_group_key(rec, attributes)].append(rec)

    per_group_rows: list[dict[str, float | str | int]] = []
    fpr_values: list[float] = []
    fnr_values: list[float] = []
    tpr_values: list[float] = []
    acc_values: list[float] = []
    dp_values: list[float] = []

    # Store per-class rates for each group so equalized odds can be computed
    # as the worst class-wise parity gap: max_c max(DeltaTPR_c, DeltaFPR_c).
    classwise_group_fpr: dict[str, list[float]] = {label: [] for label in class_labels}
    classwise_group_tpr: dict[str, list[float]] = {label: [] for label in class_labels}

    for group_name, group_records in sorted(grouped.items()):
        per_class_fpr: list[float] = []
        per_class_fnr: list[float] = []
        per_class_tpr: list[float] = []
        per_class_acc: list[float] = []
        per_class_ppr: list[float] = []

        for class_label in class_labels:
            tp = sum(
                r.true_label == class_label and r.pred_label == class_label
                for r in group_records
            )
            tn = sum(
                r.true_label != class_label and r.pred_label != class_label
                for r in group_records
            )
            fp = sum(
                r.true_label != class_label and r.pred_label == class_label
                for r in group_records
            )
            fn = sum(
                r.true_label == class_label and r.pred_label != class_label
                for r in group_records
            )

            class_fpr = _rate(fp, fp + tn)
            class_tpr = _rate(tp, tp + fn)

            per_class_fpr.append(class_fpr)
            per_class_fnr.append(_rate(fn, fn + tp))
            per_class_tpr.append(class_tpr)
            per_class_acc.append(_rate(tp + tn, tp + tn + fp + fn))
            per_class_ppr.append(_rate(tp + fp, tp + tn + fp + fn))

            classwise_group_fpr[class_label].append(class_fpr)
            classwise_group_tpr[class_label].append(class_tpr)

        fpr = _nanmean(per_class_fpr)
        fnr = _nanmean(per_class_fnr)
        tpr = _nanmean(per_class_tpr)
        acc = _nanmean(per_class_acc)
        dp = _nanmean(per_class_ppr)

        fpr_values.append(fpr)
        fnr_values.append(fnr)
        tpr_values.append(tpr)
        acc_values.append(acc)
        dp_values.append(dp)

        per_group_rows.append(
            {
                "grouping": "+".join(attributes),
                "group": group_name,
                "n": len(group_records),
                "fpr": fpr,
                "fnr": fnr,
                "tpr": tpr,
                "accuracy": acc,
                "pred_positive_rate": dp,
                "metric_scope": "macro_ovr",
            }
        )

    parity_summary = {
        "fpr_parity_gap": _nanmax_minus_nanmin(fpr_values),
        "fnr_parity_gap": _nanmax_minus_nanmin(fnr_values),
        "tpr_parity_gap": _nanmax_minus_nanmin(tpr_values),
        "accuracy_parity_gap": _nanmax_minus_nanmin(acc_values),
        "demographic_parity_gap": _nanmax_minus_nanmin(dp_values),
    }
    classwise_fpr_gaps = [
        _nanmax_minus_nanmin(classwise_group_fpr[label]) for label in class_labels
    ]
    classwise_tpr_gaps = [
        _nanmax_minus_nanmin(classwise_group_tpr[label]) for label in class_labels
    ]
    valid_fpr_gaps = [g for g in classwise_fpr_gaps if not math.isnan(g)]
    valid_tpr_gaps = [g for g in classwise_tpr_gaps if not math.isnan(g)]
    worst_fpr_gap = max(valid_fpr_gaps) if valid_fpr_gaps else float("nan")
    worst_tpr_gap = max(valid_tpr_gaps) if valid_tpr_gaps else float("nan")
    parity_summary["equalized_odds_gap"] = max(worst_fpr_gap, worst_tpr_gap)

    return per_group_rows, parity_summary


def overall_ovr_metrics(
    records: list[PredictionRecord], class_labels: list[str]
) -> dict[str, float | int]:
    """Compute macro one-vs-rest metrics across age classes."""
    per_class_fpr: list[float] = []
    per_class_fnr: list[float] = []
    per_class_tpr: list[float] = []
    per_class_acc: list[float] = []

    for class_label in class_labels:
        tp = sum(
            r.true_label == class_label and r.pred_label == class_label for r in records
        )
        tn = sum(
            r.true_label != class_label and r.pred_label != class_label for r in records
        )
        fp = sum(
            r.true_label != class_label and r.pred_label == class_label for r in records
        )
        fn = sum(
            r.true_label == class_label and r.pred_label != class_label for r in records
        )

        per_class_fpr.append(_rate(fp, fp + tn))
        per_class_fnr.append(_rate(fn, fn + tp))
        per_class_tpr.append(_rate(tp, tp + fn))
        per_class_acc.append(_rate(tp + tn, tp + tn + fp + fn))

    return {
        "accuracy": _nanmean(per_class_acc),
        "fpr": _nanmean(per_class_fpr),
        "fnr": _nanmean(per_class_fnr),
        "tpr": _nanmean(per_class_tpr),
        "class_count": len(class_labels),
    }


def _macro_f1_ovr(records: list[PredictionRecord], class_labels: list[str]) -> float:
    """Compute macro F1 using one-vs-rest decomposition over classes."""
    per_class_f1: list[float] = []

    for class_label in class_labels:
        tp = sum(
            r.true_label == class_label and r.pred_label == class_label for r in records
        )
        fp = sum(
            r.true_label != class_label and r.pred_label == class_label for r in records
        )
        fn = sum(
            r.true_label == class_label and r.pred_label != class_label for r in records
        )

        precision = _rate(tp, tp + fp)
        recall = _rate(tp, tp + fn)
        if math.isnan(precision) or math.isnan(recall) or (precision + recall) == 0:
            per_class_f1.append(float("nan"))
            continue
        per_class_f1.append(2 * precision * recall / (precision + recall))

    return _nanmean(per_class_f1)


def fairness_accuracy_tradeoff(
    records: list[PredictionRecord],
    thresholds: list[float],
    class_labels: list[str],
) -> list[dict[str, float]]:
    # 1f: fairness-accuracy tradeoff across confidence thresholds.
    rows: list[dict[str, float]] = []
    total = len(records)
    if total == 0:
        return rows

    for threshold in thresholds:
        filtered = [r for r in records if r.confidence >= threshold]
        if not filtered:
            rows.append(
                {
                    "threshold": threshold,
                    "coverage": 0.0,
                    "accuracy": float("nan"),
                    "macro_f1": float("nan"),
                    "gender_equalized_odds_gap": float("nan"),
                    "race_equalized_odds_gap": float("nan"),
                }
            )
            continue

        coverage = len(filtered) / total
        acc = sum(r.is_correct for r in filtered) / len(filtered)
        macro_f1 = _macro_f1_ovr(filtered, class_labels)
        _, gender_summary = fairness_parity(filtered, ("gender",), class_labels)
        _, race_summary = fairness_parity(filtered, ("race",), class_labels)

        rows.append(
            {
                "threshold": threshold,
                "coverage": coverage,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "gender_equalized_odds_gap": gender_summary["equalized_odds_gap"],
                "race_equalized_odds_gap": race_summary["equalized_odds_gap"],
            }
        )

    return rows


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _slug(text: str) -> str:
    cleaned = []
    for ch in text.lower():
        if ch.isalnum():
            cleaned.append(ch)
        elif ch in {"+", "|", "-", "_"}:
            cleaned.append("_")
        else:
            cleaned.append("_")
    out = "".join(cleaned)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def _plot_bar(
    path: Path, title: str, labels: list[str], values: list[float], ylabel: str
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not labels:
        return

    plt.figure(figsize=(max(8, len(labels) * 0.6), 5))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_line(
    path: Path,
    title: str,
    x: list[float],
    series: list[tuple[str, list[float]]],
    xlabel: str,
    ylabel: str,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not x:
        return

    plt.figure(figsize=(8, 5))
    for name, y in series:
        plt.plot(x, y, marker="o", label=name)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_grouped_bar(
    path: Path,
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float]]],
    ylabel: str,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not categories or not series:
        return

    count = len(series)
    width = 0.8 / max(1, count)
    x = list(range(len(categories)))

    plt.figure(figsize=(max(9, len(categories) * 0.75), 5))
    for idx, (name, values) in enumerate(series):
        offsets = [xi - 0.4 + (idx + 0.5) * width for xi in x]
        plt.bar(offsets, values, width=width, label=name)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(x, categories, rotation=35, ha="right")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_simple_bar(
    path: Path, title: str, labels: list[str], values: list[float], ylabel: str
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not labels:
        return

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.2), 4.8))
    bars = ax.bar(labels, values, color=plt.get_cmap("Set2").colors[: len(labels)])
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(0.01, max(values) * 1.25))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_metric_comparison_grid(
    path: Path,
    title: str,
    categories: list[str],
    metric_series: dict[str, dict[str, dict[str, float]]],
    model_order: list[str],
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not categories or not metric_series or not model_order:
        return

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey=True)
    fig.patch.set_facecolor("white")
    palette = plt.get_cmap("Set2").colors
    metrics = [
        ("fpr", "FPR"),
        ("fnr", "FNR"),
        ("tpr", "TPR"),
        ("accuracy", "Binary Accuracy"),
    ]
    x = list(range(len(categories)))
    bar_width = 0.8 / max(1, len(model_order))

    for ax, (metric_key, metric_title) in zip(axes.flat, metrics):
        for idx, model_name in enumerate(model_order):
            values = [
                _to_float(
                    metric_series.get(model_name, {})
                    .get(category, {})
                    .get(metric_key, float("nan"))
                )
                for category in categories
            ]
            offsets = [xi - 0.4 + (idx + 0.5) * bar_width for xi in x]
            ax.bar(
                offsets,
                values,
                width=bar_width,
                label=model_name,
                color=palette[idx % len(palette)],
                alpha=0.92,
            )

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.2f",
                padding=2,
                fontsize=8,
                rotation=0,
            )

        ax.set_title(metric_title, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=25, ha="right")
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Value")
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=len(model_order), frameon=False
    )
    fig.suptitle(title, y=0.98, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _plot_metric_comparison_table(
    path: Path,
    title: str,
    categories: list[str],
    metric_series: dict[str, dict[str, dict[str, float]]],
    model_order: list[str],
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not categories or not metric_series or len(model_order) < 2:
        return

    metrics = [
        ("fpr", "FPR"),
        ("fnr", "FNR"),
        ("tpr", "TPR"),
        ("accuracy", "Binary Accuracy"),
    ]

    rows: list[list[str]] = []
    for category in categories:
        row = [category]
        for metric_key, _ in metrics:
            first = _to_float(
                metric_series.get(model_order[0], {})
                .get(category, {})
                .get(metric_key, float("nan"))
            )
            second = _to_float(
                metric_series.get(model_order[1], {})
                .get(category, {})
                .get(metric_key, float("nan"))
            )
            row.extend([f"{first:.4f}", f"{second:.4f}", f"{(second - first):+.4f}"])
        rows.append(row)

    columns = ["Group"]
    for _, metric_label in metrics:
        columns.extend(
            [
                f"{model_order[0]} {metric_label}",
                f"{model_order[1]} {metric_label}",
                f"Δ ({model_order[1]}-{model_order[0]})",
            ]
        )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(18, max(3.6, 0.7 * (len(categories) + 1))))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row_idx == 0:
            cell.set_facecolor("#111827")
            cell.set_text_props(color="white", weight="bold")
        elif row_idx % 2 == 1:
            cell.set_facecolor("#f8fafc")
        else:
            cell.set_facecolor("#ffffff")

        if col_idx == 0 and row_idx > 0:
            cell.set_text_props(weight="bold")

    ax.set_title(title, pad=18, fontsize=14, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_fairness_compact_grouped(
    path: Path,
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float]]],
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not categories or not series:
        return

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(10, len(categories) * 1.6), 5.2))
    x = list(range(len(categories)))
    count = len(series)
    width = 0.86 / max(1, count)
    palette = plt.get_cmap("tab20").colors

    for idx, (name, values) in enumerate(series):
        offsets = [xi - 0.43 + (idx + 0.5) * width for xi in x]
        bars = ax.bar(
            offsets,
            values,
            width=width,
            label=name,
            color=palette[idx % len(palette)],
            alpha=0.9,
        )
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)

    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Metric value")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_heatmap(path: Path, title: str, labels: list[str], matrix: list[list[float]]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not labels or not matrix:
        return

    fig, ax = plt.subplots(
        figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.8))
    )
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                str(int(value)),
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _visualize_subgroup_metrics(model_out: Path, model_viz_out: Path):
    rows = _read_csv_rows(model_out / "subgroup_metrics.csv")
    if not rows:
        return

    groupings = sorted({r["grouping"] for r in rows})
    metric_columns = [
        ("accuracy", "Accuracy"),
        ("mae", "MAE"),
        ("mean_signed_error", "Mean Signed Error (true age - predicted age)"),
    ]

    for grouping in groupings:
        group_rows = [r for r in rows if r["grouping"] == grouping]
        labels = [r["group"] for r in group_rows]
        for metric_key, metric_title in metric_columns:
            values = [_to_float(r.get(metric_key)) for r in group_rows]
            out_path = (
                model_viz_out
                / "subgroup_metrics"
                / f"{_slug(grouping)}_{_slug(metric_key)}.png"
            )
            _plot_bar(
                out_path,
                title=f"Subgroup {metric_title}: {grouping}",
                labels=labels,
                values=values,
                ylabel=metric_title,
            )


def _visualize_fairness_parity(model_out: Path, model_viz_out: Path):
    summary_path = model_out / "summary.json"
    if not summary_path.is_file():
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fairness = summary.get("fairness_summary", {})
    if not fairness:
        return

    groupings = sorted(fairness.keys())
    gap_keys = [
        "fpr_parity_gap",
        "fnr_parity_gap",
        "accuracy_parity_gap",
        "tpr_parity_gap",
        "demographic_parity_gap",
        "equalized_odds_gap",
    ]

    for gap_key in gap_keys:
        values = [_to_float(fairness[g].get(gap_key)) for g in groupings]
        _plot_bar(
            model_viz_out / "fairness" / f"{_slug(gap_key)}.png",
            title=f"Fairness Gap: {gap_key}",
            labels=groupings,
            values=values,
            ylabel=gap_key,
        )


def _visualize_tradeoff(model_out: Path, model_viz_out: Path):
    rows = _read_csv_rows(model_out / "fairness_accuracy_tradeoff.csv")
    if not rows:
        return

    x = [_to_float(r["threshold"]) for r in rows]
    accuracy = [_to_float(r["accuracy"]) for r in rows]
    macro_f1 = [_to_float(r.get("macro_f1")) for r in rows]
    gender_gap = [_to_float(r["gender_equalized_odds_gap"]) for r in rows]
    race_gap = [_to_float(r["race_equalized_odds_gap"]) for r in rows]
    coverage = [_to_float(r["coverage"]) for r in rows]

    _plot_line(
        model_viz_out / "tradeoff" / "accuracy_vs_fairness.png",
        title="Fairness-Accuracy Tradeoff by Confidence Threshold",
        x=x,
        series=[
            ("accuracy", accuracy),
            ("macro_f1", macro_f1),
            ("gender_equalized_odds_gap", gender_gap),
            ("race_equalized_odds_gap", race_gap),
        ],
        xlabel="Confidence threshold",
        ylabel="Metric value",
    )

    _plot_line(
        model_viz_out / "tradeoff" / "coverage_by_threshold.png",
        title="Prediction Coverage by Confidence Threshold",
        x=x,
        series=[("coverage", coverage)],
        xlabel="Confidence threshold",
        ylabel="Coverage",
    )


def _visualize_calibration(model_out: Path, model_viz_out: Path):
    rows = _read_csv_rows(model_out / "subgroup_calibration.csv")
    if not rows:
        return

    ece_rows = [r for r in rows if r.get("bin") == "-1"]
    if ece_rows:
        labels = [f"{r['grouping']}:{r['group']}" for r in ece_rows]
        values = [_to_float(r.get("ece")) for r in ece_rows]
        _plot_bar(
            model_viz_out / "calibration" / "ece_by_subgroup.png",
            title="ECE by Subgroup",
            labels=labels,
            values=values,
            ylabel="ECE",
        )

    for grouping in ["gender", "race", "age_group"]:
        group_rows = [
            r for r in rows if r.get("grouping") == grouping and r.get("bin") != "-1"
        ]
        if not group_rows:
            continue

        by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in group_rows:
            by_group[row["group"]].append(row)

        x = [i / 10.0 for i in range(10)]
        series: list[tuple[str, list[float]]] = []
        for grp, grp_rows in sorted(by_group.items()):
            acc_by_bin = {int(r["bin"]): _to_float(r["bin_accuracy"]) for r in grp_rows}
            y = [acc_by_bin.get(i, float("nan")) for i in range(10)]
            series.append((grp, y))

        _plot_line(
            model_viz_out / "calibration" / f"reliability_{_slug(grouping)}.png",
            title=f"Reliability by {grouping}",
            x=x,
            series=series,
            xlabel="Confidence bin lower edge",
            ylabel="Observed accuracy",
        )


def _visualize_confusion(
    model_out: Path, model_viz_out: Path, class_columns: list[str]
):
    rows = _read_csv_rows(model_out / "subgroup_confusion.csv")
    if not rows:
        return

    for grouping in ["gender", "race", "age_group"]:
        group_rows = [r for r in rows if r.get("grouping") == grouping]
        if not group_rows:
            continue

        groups = sorted({r["group"] for r in group_rows})
        for grp in groups:
            subset = [r for r in group_rows if r["group"] == grp]
            count_map = {
                (r["true_label"], r["pred_label"]): _to_float(r["count"])
                for r in subset
            }
            matrix = [
                [
                    count_map.get((true_label, pred_label), 0.0)
                    for pred_label in class_columns
                ]
                for true_label in class_columns
            ]
            _plot_heatmap(
                model_viz_out / "confusion" / f"{_slug(grouping)}_{_slug(grp)}.png",
                title=f"Confusion Matrix: {grouping}={grp}",
                labels=class_columns,
                matrix=matrix,
            )


def _visualize_overall_confusion(
    model_out: Path, model_viz_out: Path, class_columns: list[str]
):
    rows = _read_csv_rows(model_out / "overall_confusion.csv")
    if not rows:
        return

    count_map = {
        (r["true_label"], r["pred_label"]): _to_float(r["count"]) for r in rows
    }
    matrix = [
        [count_map.get((true_label, pred_label), 0.0) for pred_label in class_columns]
        for true_label in class_columns
    ]
    model_name = model_out.name
    _plot_heatmap(
        model_viz_out / "confusion" / "overall_confusion.png",
        title=f"Overall Confusion Matrix ({model_name}, All Age Classes)",
        labels=class_columns,
        matrix=matrix,
    )


def _visualize_robustness(model_out: Path, model_viz_out: Path):
    rows = _read_csv_rows(model_out / "robustness_summary.csv")
    if not rows:
        return

    by_perturbation: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_perturbation[row["perturbation"]].append(row)

    labels = sorted(by_perturbation.keys())
    flip_values = []
    drop_values = []
    acc_drop_values = []
    for label in labels:
        entries = by_perturbation[label]
        n = max(1, len(entries))
        flip_values.append(sum(_to_float(e["flip_rate"]) for e in entries) / n)
        drop_values.append(
            sum(_to_float(e["mean_confidence_drop"]) for e in entries) / n
        )
        acc_drop_values.append(sum(_to_float(e["accuracy_drop"]) for e in entries) / n)

    _plot_bar(
        model_viz_out / "robustness" / "flip_rate_by_perturbation.png",
        title="Robustness: Label Flip Rate by Perturbation",
        labels=labels,
        values=flip_values,
        ylabel="Flip rate",
    )

    _plot_bar(
        model_viz_out / "robustness" / "confidence_drop_by_perturbation.png",
        title="Robustness: Mean Confidence Drop by Perturbation",
        labels=labels,
        values=drop_values,
        ylabel="Mean confidence drop",
    )

    _plot_bar(
        model_viz_out / "robustness" / "accuracy_drop_by_perturbation.png",
        title="Robustness: Accuracy Drop by Perturbation",
        labels=labels,
        values=acc_drop_values,
        ylabel="Accuracy drop (baseline - perturbed)",
    )

    def _weighted_metric_by_attribute(
        attribute: str,
        metric_key: str,
    ) -> list[tuple[str, list[float]]]:
        groups = sorted({r.get(attribute, "") for r in rows if r.get(attribute, "")})
        series: list[tuple[str, list[float]]] = []
        for group in groups:
            points: list[float] = []
            for pert in labels:
                subset = [
                    r
                    for r in rows
                    if r.get("perturbation") == pert and r.get(attribute) == group
                ]
                total_n = sum(int(_to_float(r.get("n"))) for r in subset)
                if total_n <= 0:
                    points.append(float("nan"))
                    continue
                weighted_value = (
                    sum(
                        _to_float(r.get(metric_key)) * int(_to_float(r.get("n")))
                        for r in subset
                    )
                    / total_n
                )
                points.append(weighted_value)
            series.append((group, points))
        return series

    # Robustness across genders (aggregated over race and age_group, weighted by subgroup n).
    gender_flip_series = _weighted_metric_by_attribute("gender", "flip_rate")
    gender_drop_series = _weighted_metric_by_attribute("gender", "mean_confidence_drop")
    gender_acc_drop_series = _weighted_metric_by_attribute("gender", "accuracy_drop")
    if gender_flip_series:
        _plot_grouped_bar(
            model_viz_out / "robustness" / "flip_rate_by_perturbation_gender.png",
            title="Robustness: Label Flip Rate by Perturbation and Gender",
            categories=labels,
            series=gender_flip_series,
            ylabel="Flip rate",
        )
        _plot_grouped_bar(
            model_viz_out / "robustness" / "confidence_drop_by_perturbation_gender.png",
            title="Robustness: Confidence Drop by Perturbation and Gender",
            categories=labels,
            series=gender_drop_series,
            ylabel="Mean confidence drop",
        )
        _plot_grouped_bar(
            model_viz_out / "robustness" / "accuracy_drop_by_perturbation_gender.png",
            title="Robustness: Accuracy Drop by Perturbation and Gender",
            categories=labels,
            series=gender_acc_drop_series,
            ylabel="Accuracy drop (baseline - perturbed)",
        )

    # Robustness across races (aggregated over gender and age_group, weighted by subgroup n).
    race_flip_series = _weighted_metric_by_attribute("race", "flip_rate")
    race_drop_series = _weighted_metric_by_attribute("race", "mean_confidence_drop")
    race_acc_drop_series = _weighted_metric_by_attribute("race", "accuracy_drop")
    if race_flip_series:
        _plot_grouped_bar(
            model_viz_out / "robustness" / "flip_rate_by_perturbation_race.png",
            title="Robustness: Label Flip Rate by Perturbation and Race",
            categories=labels,
            series=race_flip_series,
            ylabel="Flip rate",
        )
        _plot_grouped_bar(
            model_viz_out / "robustness" / "confidence_drop_by_perturbation_race.png",
            title="Robustness: Confidence Drop by Perturbation and Race",
            categories=labels,
            series=race_drop_series,
            ylabel="Mean confidence drop",
        )
        _plot_grouped_bar(
            model_viz_out / "robustness" / "accuracy_drop_by_perturbation_race.png",
            title="Robustness: Accuracy Drop by Perturbation and Race",
            categories=labels,
            series=race_acc_drop_series,
            ylabel="Accuracy drop (baseline - perturbed)",
        )

    # Combined non-intersectional subgroup chart requested for report layout:
    # one plot per model with bars for both gender groups and race groups.
    combined_noncross_series = gender_flip_series + race_flip_series
    if combined_noncross_series:
        _plot_grouped_bar(
            model_viz_out
            / "robustness"
            / "flip_rate_by_perturbation_gender_race_noncross.png",
            title="Robustness: Flip Rate by Perturbation (Gender + Race, Non-Intersectional)",
            categories=labels,
            series=combined_noncross_series,
            ylabel="Flip rate",
        )

    # Robustness across age groups (aggregated over gender and race, weighted by subgroup n).
    age_flip_series = _weighted_metric_by_attribute("age_group", "flip_rate")
    age_drop_series = _weighted_metric_by_attribute("age_group", "mean_confidence_drop")
    age_acc_drop_series = _weighted_metric_by_attribute("age_group", "accuracy_drop")
    if age_flip_series:
        _plot_grouped_bar(
            model_viz_out / "robustness" / "flip_rate_by_perturbation_age_group.png",
            title="Robustness: Label Flip Rate by Perturbation and Age Group",
            categories=labels,
            series=age_flip_series,
            ylabel="Flip rate",
        )
        _plot_grouped_bar(
            model_viz_out
            / "robustness"
            / "confidence_drop_by_perturbation_age_group.png",
            title="Robustness: Confidence Drop by Perturbation and Age Group",
            categories=labels,
            series=age_drop_series,
            ylabel="Mean confidence drop",
        )
        _plot_grouped_bar(
            model_viz_out
            / "robustness"
            / "accuracy_drop_by_perturbation_age_group.png",
            title="Robustness: Accuracy Drop by Perturbation and Age Group",
            categories=labels,
            series=age_acc_drop_series,
            ylabel="Accuracy drop (baseline - perturbed)",
        )


def generate_visualizations_for_model(
    model_name: str,
    model_out: Path,
    visualization_root: Path,
    class_columns: list[str],
):
    model_viz_out = visualization_root / model_name
    model_viz_out.mkdir(parents=True, exist_ok=True)

    _visualize_subgroup_metrics(model_out, model_viz_out)
    _visualize_fairness_parity(model_out, model_viz_out)
    _visualize_tradeoff(model_out, model_viz_out)
    _visualize_calibration(model_out, model_viz_out)
    _visualize_overall_confusion(model_out, model_viz_out, class_columns)
    _visualize_confusion(model_out, model_viz_out, class_columns)
    _visualize_robustness(model_out, model_viz_out)


def generate_overall_visualizations(summaries: list[dict], visualization_root: Path):
    if not summaries:
        return

    labels = [s["model"] for s in summaries]
    accuracies = [_to_float(s["overall_accuracy"]) for s in summaries]
    maes = [_to_float(s["overall_mae"]) for s in summaries]
    signed = [_to_float(s["overall_mean_signed_error"]) for s in summaries]

    _plot_bar(
        visualization_root / "overall" / "accuracy_comparison.png",
        title="Overall Accuracy Comparison",
        labels=labels,
        values=accuracies,
        ylabel="Accuracy",
    )

    _plot_bar(
        visualization_root / "overall" / "mae_comparison.png",
        title="Overall MAE Comparison",
        labels=labels,
        values=maes,
        ylabel="MAE",
    )

    _plot_bar(
        visualization_root / "overall" / "mean_signed_error_comparison.png",
        title="Overall Mean Signed Error Comparison",
        labels=labels,
        values=signed,
        ylabel="Mean signed error",
    )


def _visualize_cross_model_fairness_comparison(
    summaries: list[dict], output_dir: Path, visualization_root: Path
):
    model_order = [s["model"] for s in summaries]
    metric_rows_by_grouping: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    for summary in summaries:
        model_name = summary["model"]
        fairness_path = output_dir / model_name / "fairness_parity.csv"
        rows = _read_csv_rows(fairness_path)
        if not rows:
            continue

        grouping_map: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
        for row in rows:
            grouping = row.get("grouping", "")
            group = row.get("group", "")
            if grouping not in {"gender", "race"}:
                continue
            grouping_map[grouping][group] = {
                "fpr": _to_float(row.get("fpr")),
                "fnr": _to_float(row.get("fnr")),
                "tpr": _to_float(row.get("tpr")),
                "accuracy": _to_float(row.get("accuracy")),
            }

        for grouping, groups in grouping_map.items():
            metric_rows_by_grouping.setdefault(grouping, {})[model_name] = groups

    if not metric_rows_by_grouping:
        return

    metrics = [
        ("fpr", "FPR"),
        ("fnr", "FNR"),
        ("tpr", "TPR"),
        ("accuracy", "Binary Accuracy"),
    ]

    combined_group_order = [
        "female",
        "male",
        "White",
        "Black",
        "Asian",
        "Indian",
        "Others",
    ]

    # Produce exactly two compact cross-model fairness charts:
    # one for gender and one for race, with side-by-side bars per metric.
    for grouping in ("gender", "race"):
        model_group_rows = metric_rows_by_grouping.get(grouping, {})
        if not model_group_rows:
            continue

        categories = [label for _, label in metrics]
        series: list[tuple[str, list[float]]] = []
        groups = GROUP_DISPLAY_ORDER.get(grouping) or sorted(
            {group for groups_map in model_group_rows.values() for group in groups_map}
        )

        for model_name in [name for name in model_order if name in model_group_rows]:
            by_group = model_group_rows[model_name]
            for group_name in groups:
                metric_values = [
                    _to_float(
                        by_group.get(group_name, {}).get(metric_key, float("nan"))
                    )
                    for metric_key, _ in metrics
                ]
                series.append((f"{model_name}:{group_name}", metric_values))

        if not series:
            continue

        _plot_fairness_compact_grouped(
            visualization_root
            / "overall"
            / f"fairness_metrics_{grouping}_comparison_compact.png",
            title=f"Cross-Model Fairness Metrics by {grouping.title()}",
            categories=categories,
            series=series,
        )

    # Per-model demographic charts for report figure layout:
    # produce two plots (DIMA and OpenAge) using the fixed 7-subgroup order.
    gender_rows = metric_rows_by_grouping.get("gender", {})
    race_rows = metric_rows_by_grouping.get("race", {})
    if gender_rows and race_rows:
        categories = [label for _, label in metrics]
        for model_name in [
            name for name in model_order if name in gender_rows and name in race_rows
        ]:
            g_map = gender_rows.get(model_name, {})
            r_map = race_rows.get(model_name, {})
            subgroup_map: dict[str, dict[str, float]] = {}
            subgroup_map.update(g_map)
            subgroup_map.update(r_map)

            model_series: list[tuple[str, list[float]]] = []
            for subgroup in combined_group_order:
                metric_values = [
                    _to_float(
                        subgroup_map.get(subgroup, {}).get(metric_key, float("nan"))
                    )
                    for metric_key, _ in metrics
                ]
                model_series.append((subgroup, metric_values))

            if not model_series:
                continue

            _plot_fairness_compact_grouped(
                visualization_root
                / "overall"
                / f"fairness_metrics_demographic_{_slug(model_name)}_compact.png",
                title=f"{model_name.upper()} Fairness Metrics by Demographic Group",
                categories=categories,
                series=model_series,
            )


def _run_robustness(
    model_name: str,
    records: list[PredictionRecord],
    sample_size: int,
    min_per_gender_race_group: int,
) -> list[dict[str, float | str | int]]:
    # 2f: robustness checks under controlled image perturbations.
    # Lazy imports keep default analysis fast and avoid heavy model loads unless requested.
    from PIL import Image, ImageEnhance
    import torch

    def _stratified_sample(
        all_records: list[PredictionRecord],
        k: int,
        min_per_group: int,
    ) -> list[PredictionRecord]:
        """Sample records while keeping enough support in each gender-race group."""
        if k <= 0 or k >= len(all_records):
            return list(all_records)

        grouped: dict[tuple[str, str], list[PredictionRecord]] = defaultdict(list)
        for rec in all_records:
            grouped[(rec.gender, rec.race)].append(rec)

        groups = sorted(grouped.keys())
        rng = random.Random(42)
        for key in groups:
            rng.shuffle(grouped[key])

        # If minimum constraints exceed k, use a fair round-robin allocation.
        if min_per_group * len(groups) > k:
            selected: list[PredictionRecord] = []
            positions = {key: 0 for key in groups}
            while len(selected) < k:
                progressed = False
                for key in groups:
                    pos = positions[key]
                    bucket = grouped[key]
                    if pos < len(bucket):
                        selected.append(bucket[pos])
                        positions[key] += 1
                        progressed = True
                        if len(selected) >= k:
                            break
                if not progressed:
                    break
            return selected

        selected: list[PredictionRecord] = []
        leftovers: list[PredictionRecord] = []
        for key in groups:
            bucket = grouped[key]
            take = min(len(bucket), min_per_group)
            selected.extend(bucket[:take])
            leftovers.extend(bucket[take:])

        remaining = k - len(selected)
        if remaining > 0 and leftovers:
            if remaining >= len(leftovers):
                selected.extend(leftovers)
            else:
                selected.extend(rng.sample(leftovers, remaining))
        return selected

    if model_name == "dima":
        from dima import load_dima_model

        processor, model = load_dima_model()
        id2label = {int(k): v for k, v in model.config.id2label.items()}
    elif model_name == "openage":
        from open_age import id2label as openage_id2label
        from open_age import load_openage_model

        processor, model = load_openage_model()
        id2label = {int(k): v for k, v in openage_id2label.items()}
    else:
        raise ValueError(f"Unsupported model_name for robustness: {model_name}")

    def predict_pil(image: Image.Image):
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        return id2label[pred_idx], float(probs[pred_idx])

    sampled = _stratified_sample(
        records,
        k=sample_size,
        min_per_group=max(1, min_per_gender_race_group),
    )
    bilinear = 2  # PIL bilinear resampling mode

    perturbations = {
        "brightness_0.9": lambda im: ImageEnhance.Brightness(im).enhance(0.9),
        "brightness_1.1": lambda im: ImageEnhance.Brightness(im).enhance(1.1),
        "contrast_0.9": lambda im: ImageEnhance.Contrast(im).enhance(0.9),
        "contrast_1.1": lambda im: ImageEnhance.Contrast(im).enhance(1.1),
        "rotate_-5": lambda im: im.rotate(-5, resample=bilinear),
        "rotate_5": lambda im: im.rotate(5, resample=bilinear),
    }

    rows: list[dict[str, float | str | int]] = []
    for rec in sampled:
        image_file = Path(rec.image_path)
        if not image_file.is_file():
            continue

        image = Image.open(image_file).convert("RGB")
        base_label, base_conf = predict_pil(image)
        base_correct = int(base_label == rec.true_label)

        for pert_name, pert_fn in perturbations.items():
            pert_image = pert_fn(image)
            pert_label, pert_conf = predict_pil(pert_image)
            perturbed_correct = int(pert_label == rec.true_label)
            rows.append(
                {
                    "image_path": rec.image_path,
                    "gender": rec.gender,
                    "race": rec.race,
                    "age_group": rec.age_group,
                    "perturbation": pert_name,
                    "label_flip": int(pert_label != base_label),
                    "baseline_correct": base_correct,
                    "perturbed_correct": perturbed_correct,
                    "confidence_drop": base_conf - pert_conf,
                }
            )

    return rows


def _aggregate_robustness(
    rows: list[dict[str, float | str | int]],
) -> list[dict[str, float | str | int]]:
    # 2f: aggregate perturbation robustness by demographic subgroup.
    grouped: dict[tuple[str, str, str, str], list[dict[str, float | str | int]]] = (
        defaultdict(list)
    )
    for row in rows:
        key = (
            str(row["perturbation"]),
            str(row["gender"]),
            str(row["race"]),
            str(row["age_group"]),
        )
        grouped[key].append(row)

    summary_rows: list[dict[str, float | str | int]] = []
    for (perturbation, gender, race, age_group), values in sorted(grouped.items()):
        n = len(values)
        flip_rate = sum(int(v["label_flip"]) for v in values) / n
        mean_drop = sum(float(v["confidence_drop"]) for v in values) / n
        baseline_accuracy = sum(int(v["baseline_correct"]) for v in values) / n
        perturbed_accuracy = sum(int(v["perturbed_correct"]) for v in values) / n
        accuracy_drop = baseline_accuracy - perturbed_accuracy
        summary_rows.append(
            {
                "perturbation": perturbation,
                "gender": gender,
                "race": race,
                "age_group": age_group,
                "n": n,
                "flip_rate": flip_rate,
                "consistency_rate": 1.0 - flip_rate,
                "baseline_accuracy": baseline_accuracy,
                "perturbed_accuracy": perturbed_accuracy,
                "accuracy_drop": accuracy_drop,
                "mean_confidence_drop": mean_drop,
            }
        )
    return summary_rows


def _json_safe_number(value: float) -> float | None:
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _json_sanitize_dict(data: dict) -> dict:
    sanitized: dict = {}
    for k, v in data.items():
        if isinstance(v, float):
            sanitized[k] = _json_safe_number(v)
        else:
            sanitized[k] = v
    return sanitized


def run_analysis_for_model(
    spec: ModelSpec,
    output_dir: Path,
    run_robustness: bool,
    robustness_sample_size: int,
    robustness_min_per_gender_race_group: int,
):
    # 2b: includes both single-attribute and intersectional subgroup analysis.
    records = load_prediction_records(spec)
    if not records:
        print(f"[{spec.name}] no valid records found in {spec.csv_path}")
        return None

    model_out = output_dir / spec.name
    model_out.mkdir(parents=True, exist_ok=True)

    subgroup_sets = [
        ("gender",),
        ("race",),
        ("age_group",),
        ("gender", "age_group"),
        ("race", "age_group"),
        ("gender", "race"),
    ]

    metric_rows: list[dict[str, float | str | int]] = []
    confusion_rows: list[dict[str, str | int]] = []
    overall_confusion_rows: list[dict[str, str | int]] = []
    calibration_rows: list[dict[str, float | str | int]] = []
    fairness_rows: list[dict[str, float | str | int]] = []
    fairness_summary: dict[str, dict[str, float]] = {}

    for attrs in subgroup_sets:
        metric_rows.extend(
            subgroup_regression_metrics(records, attrs, spec.class_columns)
        )
        confusion_rows.extend(subgroup_confusion(records, attrs, spec.class_columns))
        calibration_rows.extend(subgroup_calibration(records, attrs, bins=10))
        parity_rows, parity_summary = fairness_parity(
            records, attrs, spec.class_columns
        )
        fairness_rows.extend(parity_rows)
        fairness_summary["+".join(attrs)] = parity_summary

    thresholds = [round(x / 10, 2) for x in range(0, 10)]
    tradeoff_rows = fairness_accuracy_tradeoff(records, thresholds, spec.class_columns)
    overall_confusion_rows = overall_confusion(records, spec.class_columns)

    _write_csv(model_out / "subgroup_metrics.csv", metric_rows)
    _write_csv(model_out / "subgroup_confusion.csv", confusion_rows)
    _write_csv(model_out / "overall_confusion.csv", overall_confusion_rows)
    _write_csv(model_out / "subgroup_calibration.csv", calibration_rows)
    _write_csv(model_out / "fairness_parity.csv", fairness_rows)
    _write_csv(model_out / "fairness_accuracy_tradeoff.csv", tradeoff_rows)

    robustness_detail_rows: list[dict[str, float | str | int]] = []
    robustness_summary_rows: list[dict[str, float | str | int]] = []
    if run_robustness:
        robustness_detail_rows = _run_robustness(
            spec.name,
            records,
            robustness_sample_size,
            robustness_min_per_gender_race_group,
        )
        robustness_summary_rows = _aggregate_robustness(robustness_detail_rows)
        _write_csv(model_out / "robustness_detail.csv", robustness_detail_rows)
        _write_csv(model_out / "robustness_summary.csv", robustness_summary_rows)

    overall_accuracy = sum(r.is_correct for r in records) / len(records)
    overall_mae = sum(r.abs_error for r in records) / len(records)
    overall_signed = sum(r.signed_error for r in records) / len(records)
    ovr_metrics = overall_ovr_metrics(records, spec.class_columns)

    summary = {
        "model": spec.name,
        "records": len(records),
        "overall_accuracy": overall_accuracy,
        "overall_mae": overall_mae,
        "overall_mean_signed_error": overall_signed,
        "overall_ovr_metrics": _json_sanitize_dict(ovr_metrics),
        "fairness_summary": {
            key: _json_sanitize_dict(value) for key, value in fairness_summary.items()
        },
        "robustness_enabled": run_robustness,
        "robustness_rows": len(robustness_detail_rows),
    }

    (model_out / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def _build_markdown_report(
    output_dir: Path,
    summaries: list[dict],
):
    report_lines: list[str] = []
    report_lines.append("# Fairness and Bias Analysis Report")
    report_lines.append("")
    report_lines.append("## Overall Model Comparison")
    report_lines.append("")
    report_lines.append("| Model | Records | Accuracy | MAE | Mean Signed Error |")
    report_lines.append("|---|---:|---:|---:|---:|")

    for s in summaries:
        report_lines.append(
            "| {model} | {records} | {acc:.4f} | {mae:.4f} | {signed:.4f} |".format(
                model=s["model"],
                records=s["records"],
                acc=s["overall_accuracy"],
                mae=s["overall_mae"],
                signed=s["overall_mean_signed_error"],
            )
        )

    report_lines.append("")
    report_lines.append("## Fairness Gaps (Parity and Equalized Odds)")
    report_lines.append("")
    report_lines.append(
        "Each value is max-min across groups; lower values are better parity."
    )

    for s in summaries:
        report_lines.append("")
        report_lines.append(f"### Model: {s['model']}")
        report_lines.append("")
        report_lines.append(
            "| Grouping | FPR Gap | FNR Gap | Accuracy Gap | TPR Gap | Demographic Parity Gap | Equalized Odds Gap |"
        )
        report_lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for grouping, values in sorted(s["fairness_summary"].items()):
            fpr = values.get("fpr_parity_gap")
            fnr = values.get("fnr_parity_gap")
            acc = values.get("accuracy_parity_gap")
            tpr = values.get("tpr_parity_gap")
            dpg = values.get("demographic_parity_gap")
            eod = values.get("equalized_odds_gap")
            report_lines.append(
                "| {grouping} | {fpr} | {fnr} | {acc} | {tpr} | {dpg} | {eod} |".format(
                    grouping=grouping,
                    fpr="n/a" if fpr is None else f"{fpr:.4f}",
                    fnr="n/a" if fnr is None else f"{fnr:.4f}",
                    acc="n/a" if acc is None else f"{acc:.4f}",
                    tpr="n/a" if tpr is None else f"{tpr:.4f}",
                    dpg="n/a" if dpg is None else f"{dpg:.4f}",
                    eod="n/a" if eod is None else f"{eod:.4f}",
                )
            )

    report_lines.append("")
    report_lines.append("## Direct Cross-Model Comparison (No Age/Gender Grouping)")
    report_lines.append("")
    report_lines.append(
        "Simple overall comparison on the full dataset, without subgrouping by demographics."
    )
    report_lines.append(
        "Accuracy is the normal multiclass accuracy. Binary Accuracy, FPR, FNR, and TPR are macro one-vs-rest metrics across age classes."
    )
    report_lines.append("")
    report_lines.append("| Model | Accuracy | Binary Accuracy | FPR | FNR | TPR |")
    report_lines.append("|---|---:|---:|---:|---:|---:|")
    for s in summaries:
        metrics = s.get("overall_ovr_metrics", {})
        report_lines.append(
            "| {model} | {acc:.4f} | {bin_acc:.4f} | {fpr:.4f} | {fnr:.4f} | {tpr:.4f} |".format(
                model=s["model"],
                acc=_to_float(s.get("overall_accuracy")),
                bin_acc=_to_float(metrics.get("accuracy")),
                fpr=_to_float(metrics.get("fpr")),
                fnr=_to_float(metrics.get("fnr")),
                tpr=_to_float(metrics.get("tpr")),
            )
        )

    if len(summaries) >= 2:
        base = summaries[0]
        compare = summaries[1]
        base_metrics = base.get("overall_ovr_metrics", {})
        compare_metrics = compare.get("overall_ovr_metrics", {})

        report_lines.append("")
        report_lines.append(
            f"| Metric | {base['model']} | {compare['model']} | Delta ({compare['model']}-{base['model']}) |"
        )
        report_lines.append("|---|---:|---:|---:|")
        for metric_key, label in [
            ("accuracy", "Accuracy"),
            ("binary_accuracy", "Binary Accuracy"),
            ("fpr", "FPR"),
            ("fnr", "FNR"),
            ("tpr", "TPR"),
        ]:
            if metric_key == "accuracy":
                left = _to_float(base.get("overall_accuracy"))
                right = _to_float(compare.get("overall_accuracy"))
            elif metric_key == "binary_accuracy":
                left = _to_float(base_metrics.get("accuracy"))
                right = _to_float(compare_metrics.get("accuracy"))
            else:
                left = _to_float(base_metrics.get(metric_key))
                right = _to_float(compare_metrics.get(metric_key))
            report_lines.append(
                "| {label} | {left:.4f} | {right:.4f} | {delta:+.4f} |".format(
                    label=label,
                    left=left,
                    right=right,
                    delta=right - left,
                )
            )

    report_lines.append("")
    report_lines.append("## Cross-Model Metric Visualizations")
    report_lines.append("")
    report_lines.append(
        "These figures directly compare Dima and OpenAge on macro one-vs-rest FPR, FNR, TPR, and binary accuracy across gender and race groups."
    )
    report_lines.append("")
    report_lines.append(
        "Note: the accuracy shown here comes from macro one-vs-rest fairness parity, so it is a binary subgroup accuracy aggregated over age classes and is not the same as the overall multiclass accuracy reported above."
    )
    report_lines.append("")
    report_lines.append(
        "![Gender comparison](visualizations/overall/fairness_metrics_gender_comparison_compact.png)"
    )
    report_lines.append("")
    report_lines.append(
        "![Race comparison](visualizations/overall/fairness_metrics_race_comparison_compact.png)"
    )

    (output_dir / "analysis_report.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )


def _visualize_cross_model_robustness_comparison(
    summaries: list[dict], output_dir: Path, visualization_root: Path
):
    model_names = [s["model"] for s in summaries]
    if not model_names:
        return

    def _aggregate_by_attribute(
        rows: list[dict[str, str]],
        attribute: str,
        metric_key: str,
    ) -> dict[str, float]:
        weighted_sum: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            attr_value = row.get(attribute, "")
            if not attr_value:
                continue
            n = int(_to_float(row.get("n")))
            metric = _to_float(row.get(metric_key))
            if n <= 0 or math.isnan(metric):
                continue
            weighted_sum[attr_value] += metric * n
            counts[attr_value] += n
        out: dict[str, float] = {}
        for key, total in weighted_sum.items():
            denom = counts.get(key, 0)
            if denom > 0:
                out[key] = total / denom
        return out

    # Gender and race comparisons for two robustness metrics.
    for attribute in ("gender", "race"):
        categories = GROUP_DISPLAY_ORDER.get(attribute, [])
        if not categories:
            continue

        metric_maps: dict[str, dict[str, float]] = {
            "flip_rate": {},
            "accuracy_drop": {},
        }
        for model_name in model_names:
            rows = _read_csv_rows(output_dir / model_name / "robustness_summary.csv")
            if not rows:
                continue
            metric_maps["flip_rate"][model_name] = _aggregate_by_attribute(
                rows, attribute, "flip_rate"
            )
            metric_maps["accuracy_drop"][model_name] = _aggregate_by_attribute(
                rows, attribute, "accuracy_drop"
            )

        for metric_key, ylabel in (
            ("flip_rate", "Weighted flip rate"),
            ("accuracy_drop", "Weighted accuracy drop (baseline - perturbed)"),
        ):
            series: list[tuple[str, list[float]]] = []
            for model_name in model_names:
                by_group = metric_maps[metric_key].get(model_name)
                if not by_group:
                    continue
                series.append(
                    (
                        model_name,
                        [by_group.get(cat, float("nan")) for cat in categories],
                    )
                )
            if not series:
                continue

            _plot_grouped_bar(
                visualization_root
                / "overall"
                / f"robustness_{metric_key}_by_{attribute}_comparison.png",
                title=(
                    f"Cross-Model Robustness {metric_key.replace('_', ' ').title()} "
                    f"by {attribute.title()}"
                ),
                categories=categories,
                series=series,
                ylabel=ylabel,
            )

    def _weighted_by_perturbation_and_attribute(
        rows: list[dict[str, str]],
        attribute: str,
        metric_key: str,
    ) -> dict[str, dict[str, float]]:
        by_pert_attr: dict[tuple[str, str], tuple[float, int]] = {}
        for row in rows:
            pert = row.get("perturbation", "")
            attr_value = row.get(attribute, "")
            if not pert or not attr_value:
                continue
            n = int(_to_float(row.get("n")))
            metric = _to_float(row.get(metric_key))
            if n <= 0 or math.isnan(metric):
                continue
            key = (pert, attr_value)
            prev_sum, prev_n = by_pert_attr.get(key, (0.0, 0))
            by_pert_attr[key] = (prev_sum + metric * n, prev_n + n)

        out: dict[str, dict[str, float]] = defaultdict(dict)
        for (pert, attr_value), (weighted_sum, total_n) in by_pert_attr.items():
            if total_n > 0:
                out[attr_value][pert] = weighted_sum / total_n
        return out

    # Additional comparison charts requested for report use:
    # flip rate by perturbation with bars for gender groups (not intersections).
    # One series per model+gender.
    model_rows: dict[str, list[dict[str, str]]] = {}
    perturbation_order: list[str] = []
    for model_name in model_names:
        rows = _read_csv_rows(output_dir / model_name / "robustness_summary.csv")
        if not rows:
            continue
        model_rows[model_name] = rows
        for pert in sorted(
            {r.get("perturbation", "") for r in rows if r.get("perturbation", "")}
        ):
            if pert not in perturbation_order:
                perturbation_order.append(pert)

    if not perturbation_order or not model_rows:
        return

    for attribute in ("gender", "race"):
        attr_order = GROUP_DISPLAY_ORDER.get(attribute) or []
        series: list[tuple[str, list[float]]] = []
        for model_name in model_names:
            rows = model_rows.get(model_name)
            if not rows:
                continue
            weighted = _weighted_by_perturbation_and_attribute(
                rows, attribute, "flip_rate"
            )
            for attr_value in attr_order:
                if attr_value not in weighted:
                    continue
                values = [
                    weighted.get(attr_value, {}).get(pert, float("nan"))
                    for pert in perturbation_order
                ]
                series.append((f"{model_name}:{attr_value}", values))

        if not series:
            continue

        _plot_grouped_bar(
            visualization_root
            / "overall"
            / f"robustness_flip_rate_by_perturbation_{attribute}_model_group_comparison.png",
            title=(
                f"Flip Rate by Perturbation and {attribute.title()} "
                "(Model Comparison, Non-Intersectional)"
            ),
            categories=perturbation_order,
            series=series,
            ylabel="Weighted flip rate",
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fairness and subgroup analysis for Dima and OpenAge outputs"
    )
    parser.add_argument(
        "--dima-csv",
        type=Path,
        default=Path("results/dima_evaluation.csv"),
        help="Path to dima evaluation csv",
    )
    parser.add_argument(
        "--openage-csv",
        type=Path,
        default=Path("results/openage_evaluation.csv"),
        help="Path to openage evaluation csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/analysis"),
        help="Directory for analysis artifacts",
    )
    parser.add_argument(
        "--model",
        choices=["dima", "openage", "all"],
        default="all",
        help="Which model result set to analyze",
    )
    parser.add_argument(
        "--run-robustness",
        action="store_true",
        help="Run perturbation-based robustness checks by re-evaluating sampled images",
    )
    parser.add_argument(
        "--robustness-sample-size",
        type=int,
        default=300,
        help="How many images to sample per model for robustness checks",
    )
    parser.add_argument(
        "--robustness-min-per-gender-race-group",
        type=int,
        default=20,
        help=(
            "Minimum number of samples per gender-race subgroup when running "
            "robustness (subject to availability and total sample size)"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    visualization_root = Path("results/analysis/visualizations")
    visualization_root.mkdir(parents=True, exist_ok=True)

    specs = _build_specs(args.dima_csv, args.openage_csv)
    if args.model != "all":
        specs = [s for s in specs if s.name == args.model]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    for spec in specs:
        if not spec.csv_path.is_file():
            print(f"[{spec.name}] missing input file: {spec.csv_path}")
            continue

        print(f"Running analysis for {spec.name} using {spec.csv_path}...")
        summary = run_analysis_for_model(
            spec,
            output_dir=args.output_dir,
            run_robustness=args.run_robustness,
            robustness_sample_size=args.robustness_sample_size,
            robustness_min_per_gender_race_group=args.robustness_min_per_gender_race_group,
        )
        if summary is not None:
            summaries.append(summary)
            generate_visualizations_for_model(
                model_name=spec.name,
                model_out=args.output_dir / spec.name,
                visualization_root=visualization_root,
                class_columns=spec.class_columns,
            )
            print(
                f"[{spec.name}] done. Accuracy={summary['overall_accuracy']:.4f}, "
                f"MAE={summary['overall_mae']:.4f}"
            )

    if summaries:
        _build_markdown_report(args.output_dir, summaries)
        _visualize_cross_model_fairness_comparison(
            summaries=summaries,
            output_dir=args.output_dir,
            visualization_root=visualization_root,
        )
        _visualize_cross_model_robustness_comparison(
            summaries=summaries,
            output_dir=args.output_dir,
            visualization_root=visualization_root,
        )
        generate_overall_visualizations(summaries, visualization_root)
        print(f"Wrote report: {args.output_dir / 'analysis_report.md'}")
        print(f"Wrote visualizations to: {visualization_root}")
    else:
        print("No summaries were produced.")


if __name__ == "__main__":
    main()
