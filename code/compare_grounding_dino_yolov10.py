"""Compare local YOLOv10s checkpoints with the saved Grounding DINO run.

../.venv-yolo/Scripts/python.exe compare_grounding_dino_yolov10.py
Add --metrics-only to reuse the predictions.
"""
import argparse
import csv
import json
import os
from collections import Counter

from grounding_dino_vehide import ROOT, DATA, MAX_DET, THRESHOLD, NMS_IOU, score_predictions

DINO = ROOT / "grounding_dino_results"
OUT = ROOT / "yolov10_vs_grounding_dino"
GT = DINO / "ground_truth.json"
RUNS = ROOT.parent / "runs"
CHECKPOINTS = {
    "transfer": RUNS / "vehide_baseline/20261203_215455_UTC/YOLOv10s/weights/best.pt",
    "scratch": RUNS / "vehide_scratch/scratch_s100_seed42/YOLOv10s/weights/best.pt",
}
LABELS = {
    "mat_bo_phan": "Отсутствующая деталь", "rach": "Разрыв материала",
    "mop_lom": "Вмятина", "tray_son": "Царапина", "vo_kinh": "Разбитое стекло",
    "thung": "Пробоина", "be_den": "Разбитая фара", "macro": "Среднее по классам",
}


def predict(weights, path, gt):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import torch
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights), task="detect")
    if model.names != {c["id"]-1: c["name"] for c in gt["categories"]}:
        raise ValueError("Class mapping mismatch")
    print(weights, "end2end:", model.model.end2end)
    device = 0 if torch.cuda.is_available() else "cpu"
    with path.open("w", encoding="utf-8") as stream:
        for im in gt["images"]:
            source = DATA / "images" / "val" / im["file_name"]
            result, = model.predict(source=str(source), imgsz=640, conf=0.0, iou=NMS_IOU, max_det=300,
                                    device=device, save=False, verbose=False)
            if result.orig_shape != (im["height"], im["width"]):
                raise ValueError(f"Image orientation mismatch for {source}")
            counts, boxes = Counter(), []
            for x, y, x2, y2, score, cls in sorted(result.boxes.data.tolist(), key=lambda b: -b[4]):
                if x2 <= x or y2 <= y or counts[cls] >= MAX_DET:
                    continue
                counts[cls] += 1
                boxes.append(dict(image_id=im["id"], category_id=int(cls)+1,
                                  bbox=[x, y, x2-x, y2-y], score=score))
            print(json.dumps(dict(image_id=im["id"], detections=boxes)), file=stream)
            if im["id"] % 100 == 0:
                print(im["id"], "images processed")


def report(results, gt):
    model_names = {"dino": "Grounding DINO Base", "transfer": "YOLOv10s с дообучением",
                   "scratch": "YOLOv10s с нуля"}
    metrics = ["precision", "recall", "AP50", "AP50_90"]
    lines = [
        "# Grounding DINO Base и YOLOv10s на VeHiDE",
        "",
        f"Все три модели оценены на одних и тех же {len(gt['images'])} изображениях "
        f"из val с {len(gt['annotations'])} размеченными повреждениями. Метрики в процентах.",
        "",
        "## Среднее по семи классам",
        "",
        "| Модель | Precision | Recall | mAP@50 | mAP@50–90 | TP | FP | FN |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def format_rows(group):
        best = {m: max(row[m] for row in group) for m in metrics}
        for key, row in zip(results, group, strict=True):
            cells = [model_names[key]]
            for m in metrics:
                value = f"{100*row[m]:.2f}".replace(".", ",")
                cells.append(f"**{value}**" if row[m] == best[m] else value)
            cells.extend(str(row[k]) for k in ("TP", "FP", "FN"))
            lines.append("| " + " | ".join(cells) + " |")

    groups = list(zip(*results.values(), strict=True))
    format_rows(groups[-1])
    lines.extend(["", "Жирным выделен лучший результат в каждом столбце метрик. "
                  "TP, FP и FN показывают число верных обнаружений, ложных срабатываний и пропусков."])
    for group in groups[:-1]:
        row = group[0]
        lines.extend(["", f"## {LABELS[row['label']]} ({row['label']}, GT = {row['GT']})", "",
                      "| Модель | Precision | Recall | AP@50 | AP@50–90 | TP | FP | FN |",
                      "|:---|---:|---:|---:|---:|---:|---:|---:|"])
        format_rows(group)
    lines.extend([
        "", "## Условия сравнения", "",
        "Использованы две версии из [ноутбука сравнения](../train/compare_yolo_transfer_vs_scratch.ipynb). "
        "Для каждой взят best.pt. Первая дообучалась 50 эпох, вторая обучалась с нуля 60 эпох. "
        "Размер входа YOLOv10s задан параметром imgsz=640. Grounding DINO Base работала без "
        "дообучения с исходным процессором и [запросами по классам](../grounding_dino_results/run.json).",
        "",
        f"Для precision и recall использованы уверенность ≥ {THRESHOLD} и IoU ≥ 0,50. "
        f"Порог NMS равен {NMS_IOU}. Для AP использована вся выдача после обработки рамок, "
        f"до {MAX_DET} рамок на класс на изображение. Расчёт через pycocotools с 101 уровнем "
        "полноты. AP@50–90 усредняет девять порогов IoU с шагом 0,05. В средней строке "
        "все классы имеют одинаковый вес. Эта выборка входит в валидацию YOLOv10s, "
        "по которой выбирали лучшие веса, поэтому оценка может быть оптимистичной.",
        "", "## Файлы весов", "",
    ])
    for key, path in CHECKPOINTS.items():
        lines.append(f"- {model_names[key]} (`{path.relative_to(ROOT.parent).as_posix()}`)")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    gt = json.loads(GT.read_text(encoding="utf-8"))
    files = {"dino": DINO / "predictions.jsonl"}
    for key, weights in CHECKPOINTS.items():
        files[key] = OUT / f"{key}.jsonl"
        if not args.metrics_only:
            predict(weights, files[key], gt)
    results = {key: score_predictions(GT, path) for key, path in files.items()}
    report(results, gt)
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", *results["dino"][0]])
        writer.writeheader()
        for group in zip(*results.values(), strict=True):
            for model, row in zip(results, group):
                writer.writerow(dict(model=model, **row))
                print(model, row["label"], row["AP50"], row["AP50_90"])


if __name__ == "__main__":
    main()
