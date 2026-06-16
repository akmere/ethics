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
	true_binary: int
	pred_binary: int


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


def _binary_age_label(age_value: float, threshold: int = 40) -> int:
	return int(age_value >= threshold)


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
				true_binary=_binary_age_label(float(true_age)),
				pred_binary=_binary_age_label(pred_age),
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


def _group_key(record: PredictionRecord, attributes: tuple[str, ...]) -> str:
	return "|".join(str(getattr(record, attr)) for attr in attributes)


def subgroup_regression_metrics(
	records: list[PredictionRecord],
	attributes: tuple[str, ...],
) -> list[dict[str, float | str | int]]:
	# 2a + 2d: subgroup accuracy/MAE and mean signed error by demographic group.
	grouped: dict[str, list[PredictionRecord]] = defaultdict(list)
	for rec in records:
		grouped[_group_key(rec, attributes)].append(rec)

	rows: list[dict[str, float | str | int]] = []
	for group_name, group_records in sorted(grouped.items()):
		n = len(group_records)
		acc = sum(r.is_correct for r in group_records) / n
		mae = sum(r.abs_error for r in group_records) / n
		signed = sum(r.signed_error for r in group_records) / n
		row: dict[str, float | str | int] = {
			"grouping": "+".join(attributes),
			"group": group_name,
			"n": n,
			"accuracy": acc,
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
) -> tuple[list[dict[str, float | str | int]], dict[str, float]]:
	# 1a/1b/1c/1d/1e: FNR, FPR, accuracy, TPR parity and equalized odds gap.
	grouped: dict[str, list[PredictionRecord]] = defaultdict(list)
	for rec in records:
		grouped[_group_key(rec, attributes)].append(rec)

	per_group_rows: list[dict[str, float | str | int]] = []
	fpr_values: list[float] = []
	fnr_values: list[float] = []
	tpr_values: list[float] = []
	acc_values: list[float] = []

	for group_name, group_records in sorted(grouped.items()):
		tp = sum(r.true_binary == 1 and r.pred_binary == 1 for r in group_records)
		tn = sum(r.true_binary == 0 and r.pred_binary == 0 for r in group_records)
		fp = sum(r.true_binary == 0 and r.pred_binary == 1 for r in group_records)
		fn = sum(r.true_binary == 1 and r.pred_binary == 0 for r in group_records)

		fpr = _rate(fp, fp + tn)
		fnr = _rate(fn, fn + tp)
		tpr = _rate(tp, tp + fn)
		acc = _rate(tp + tn, tp + tn + fp + fn)

		fpr_values.append(fpr)
		fnr_values.append(fnr)
		tpr_values.append(tpr)
		acc_values.append(acc)

		per_group_rows.append(
			{
				"grouping": "+".join(attributes),
				"group": group_name,
				"n": len(group_records),
				"tp": tp,
				"tn": tn,
				"fp": fp,
				"fn": fn,
				"fpr": fpr,
				"fnr": fnr,
				"tpr": tpr,
				"accuracy": acc,
			}
		)

	parity_summary = {
		"fpr_parity_gap": _nanmax_minus_nanmin(fpr_values),
		"fnr_parity_gap": _nanmax_minus_nanmin(fnr_values),
		"tpr_parity_gap": _nanmax_minus_nanmin(tpr_values),
		"accuracy_parity_gap": _nanmax_minus_nanmin(acc_values),
	}
	parity_summary["equalized_odds_gap"] = max(
		parity_summary["fpr_parity_gap"], parity_summary["tpr_parity_gap"]
	)

	return per_group_rows, parity_summary


def fairness_accuracy_tradeoff(
	records: list[PredictionRecord],
	thresholds: list[float],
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
					"gender_equalized_odds_gap": float("nan"),
					"race_equalized_odds_gap": float("nan"),
				}
			)
			continue

		coverage = len(filtered) / total
		acc = sum(r.is_correct for r in filtered) / len(filtered)
		_, gender_summary = fairness_parity(filtered, ("gender",))
		_, race_summary = fairness_parity(filtered, ("race",))

		rows.append(
			{
				"threshold": threshold,
				"coverage": coverage,
				"accuracy": acc,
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


def _run_robustness(
	model_name: str,
	records: list[PredictionRecord],
	sample_size: int,
) -> list[dict[str, float | str | int]]:
	# 2f: robustness checks under controlled image perturbations.
	# Lazy imports keep default analysis fast and avoid heavy model loads unless requested.
	from PIL import Image, ImageEnhance
	import torch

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

	random.seed(42)
	sampled = records if sample_size <= 0 else random.sample(records, min(sample_size, len(records)))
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

		for pert_name, pert_fn in perturbations.items():
			pert_image = pert_fn(image)
			pert_label, pert_conf = predict_pil(pert_image)
			rows.append(
				{
					"image_path": rec.image_path,
					"gender": rec.gender,
					"race": rec.race,
					"age_group": rec.age_group,
					"perturbation": pert_name,
					"label_flip": int(pert_label != base_label),
					"confidence_drop": base_conf - pert_conf,
				}
			)

	return rows


def _aggregate_robustness(rows: list[dict[str, float | str | int]]) -> list[dict[str, float | str | int]]:
	# 2f: aggregate perturbation robustness by demographic subgroup.
	grouped: dict[tuple[str, str, str], list[dict[str, float | str | int]]] = defaultdict(list)
	for row in rows:
		key = (str(row["perturbation"]), str(row["gender"]), str(row["race"]))
		grouped[key].append(row)

	summary_rows: list[dict[str, float | str | int]] = []
	for (perturbation, gender, race), values in sorted(grouped.items()):
		n = len(values)
		flip_rate = sum(int(v["label_flip"]) for v in values) / n
		mean_drop = sum(float(v["confidence_drop"]) for v in values) / n
		summary_rows.append(
			{
				"perturbation": perturbation,
				"gender": gender,
				"race": race,
				"n": n,
				"flip_rate": flip_rate,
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
	calibration_rows: list[dict[str, float | str | int]] = []
	fairness_rows: list[dict[str, float | str | int]] = []
	fairness_summary: dict[str, dict[str, float]] = {}

	for attrs in subgroup_sets:
		metric_rows.extend(subgroup_regression_metrics(records, attrs))
		confusion_rows.extend(subgroup_confusion(records, attrs, spec.class_columns))
		calibration_rows.extend(subgroup_calibration(records, attrs, bins=10))
		parity_rows, parity_summary = fairness_parity(records, attrs)
		fairness_rows.extend(parity_rows)
		fairness_summary["+".join(attrs)] = parity_summary

	thresholds = [round(x / 10, 2) for x in range(0, 10)]
	tradeoff_rows = fairness_accuracy_tradeoff(records, thresholds)

	_write_csv(model_out / "subgroup_metrics.csv", metric_rows)
	_write_csv(model_out / "subgroup_confusion.csv", confusion_rows)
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
		)
		robustness_summary_rows = _aggregate_robustness(robustness_detail_rows)
		_write_csv(model_out / "robustness_detail.csv", robustness_detail_rows)
		_write_csv(model_out / "robustness_summary.csv", robustness_summary_rows)

	overall_accuracy = sum(r.is_correct for r in records) / len(records)
	overall_mae = sum(r.abs_error for r in records) / len(records)
	overall_signed = sum(r.signed_error for r in records) / len(records)

	summary = {
		"model": spec.name,
		"records": len(records),
		"overall_accuracy": overall_accuracy,
		"overall_mae": overall_mae,
		"overall_mean_signed_error": overall_signed,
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
			"| Grouping | FPR Gap | FNR Gap | Accuracy Gap | TPR Gap | Equalized Odds Gap |"
		)
		report_lines.append("|---|---:|---:|---:|---:|---:|")
		for grouping, values in sorted(s["fairness_summary"].items()):
			fpr = values.get("fpr_parity_gap")
			fnr = values.get("fnr_parity_gap")
			acc = values.get("accuracy_parity_gap")
			tpr = values.get("tpr_parity_gap")
			eod = values.get("equalized_odds_gap")
			report_lines.append(
				"| {grouping} | {fpr} | {fnr} | {acc} | {tpr} | {eod} |".format(
					grouping=grouping,
					fpr="n/a" if fpr is None else f"{fpr:.4f}",
					fnr="n/a" if fnr is None else f"{fnr:.4f}",
					acc="n/a" if acc is None else f"{acc:.4f}",
					tpr="n/a" if tpr is None else f"{tpr:.4f}",
					eod="n/a" if eod is None else f"{eod:.4f}",
				)
			)

	(output_dir / "analysis_report.md").write_text(
		"\n".join(report_lines) + "\n",
		encoding="utf-8",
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
	return parser.parse_args()


def main():
	args = parse_args()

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
		)
		if summary is not None:
			summaries.append(summary)
			print(
				f"[{spec.name}] done. Accuracy={summary['overall_accuracy']:.4f}, "
				f"MAE={summary['overall_mae']:.4f}"
			)

	if summaries:
		_build_markdown_report(args.output_dir, summaries)
		print(f"Wrote report: {args.output_dir / 'analysis_report.md'}")
	else:
		print("No summaries were produced.")


if __name__ == "__main__":
	main()

