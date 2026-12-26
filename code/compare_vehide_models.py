"""Compare the two Grounding DINO Base checkpoints and YOLOv10s Transfer.

Run with ../.venv-yolo/Scripts/python.exe compare_vehide_models.py
Use --metrics-only to reuse the two additional prediction files.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from types import SimpleNamespace

from compare_grounding_dino_yolov10 import CHECKPOINTS, LABELS, GT, predict
from grounding_dino_vehide import ROOT, REVISION, detections, score_predictions

RUN = ROOT / "runs/grounding_dino_base/vehide_base_seed42"
OUT = ROOT / "vehide_model_comparison"
CACHE = ROOT / ".cache/vehide_model_comparison"
TRUTH = RUN / "val_ground_truth.json"
FILES = {
    "zero": CACHE / "zero.jsonl",
    "tuned": RUN / "val_predictions.jsonl",
    "transfer": CACHE / "transfer.jsonl",
}
MODELS = {"zero": "DINO Base без дообучения", "tuned": "DINO Base после дообучения",
          "transfer": "YOLOv10s Transfer"}
METRICS = {"precision": "Precision", "recall": "Recall", "AP50": "AP@50", "AP50_90": "AP@50–90"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def predict_zero(gt, experiment):
    import torch
    from train.grounding_dino_training import Config, CAPTION, batch_data, load_base

    cfg = Config(**experiment["settings"])
    if experiment["caption"] != CAPTION or experiment["revision"] != REVISION:
        raise ValueError("Incompatible prompt or model revision")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    model, processor, groups = load_base(cfg)
    model.eval()
    images = gt["images"]
    temp = FILES["zero"].with_suffix(".tmp")
    with torch.inference_mode(), temp.open("w", encoding="utf8") as stream:
        for start in range(0, len(images), cfg.batch):
            batch = images[start:start+cfg.batch]
            inputs, _ = batch_data(processor, [(im["file_name"], []) for im in batch], "val")
            output = model(**inputs)
            for i, im in enumerate(batch):
                single = SimpleNamespace(logits=output.logits[i:i+1], pred_boxes=output.pred_boxes[i:i+1])
                preds = list(detections(single, groups, im))
                print(json.dumps(dict(image_id=im["id"], detections=preds)), file=stream)
            if start % 100 == 0:
                print("Grounding DINO Base", start + len(batch), "/", len(images), flush=True)
    temp.replace(FILES["zero"])


def sample_ids(gt, sample):
    def boxes(data):
        result = defaultdict(list)
        for obj in data["annotations"]:
            result[obj["image_id"]].append((obj["category_id"], obj["bbox"]))
        return result

    full_boxes, small_boxes = boxes(gt), boxes(sample)
    names = {im["file_name"]: im for im in gt["images"]}
    ids = {}
    if gt["categories"] != sample["categories"] or len(names) != len(gt["images"]):
        raise ValueError("Category order mismatch or repeated filename")
    for im in sample["images"]:
        orig = names[im["file_name"]]
        old, new = orig["id"], im["id"]
        if dict(orig, id=new) != im or full_boxes[old] != small_boxes[new] or old in ids:
            raise ValueError(f"Mismatch for image {old}")
        ids[old] = new
    return ids


def extract_subset(src, dest, ids):
    selected = {}
    with src.open(encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            old = record["image_id"]
            if any(item["image_id"] != old for item in record["detections"]):
                raise ValueError(f"Detection assigned to wrong image in {src}")
            if old in ids:
                new = ids[old]
                record["image_id"] = new
                for det in record["detections"]:
                    det["image_id"] = new
                selected[new] = record
    with dest.open("w", encoding="utf8") as stream:
        for i in sorted(ids.values()):
            print(json.dumps(selected[i]), file=stream)


def check_results(result, source, model, ap_tol=1e-7):
    with source.open(encoding="utf-8-sig") as stream:
        ref = [r for r in csv.DictReader(stream) if r.get("model", model) == model]
    for actual, expected in zip(result, ref, strict=True):
        if actual["label"] != expected["label"] or any(
            not math.isclose(actual[k], float(expected[k]), abs_tol=ap_tol if k.startswith("AP") else 1e-7)
            for k in ("GT", "TP", "FP", "FN", *METRICS)
        ):
            raise ValueError(f"Disagreement with {source}: {actual}")


def pct(x):
    return f"{100*x:.2f}".replace(".", ",")


def save_tables(data, name, count):
    groups = list(zip(*data.values(), strict=True))
    with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Класс", "Модель", "GT", "TP", "FP", "FN", *METRICS.values()])
        for group in groups:
            for model, row in zip(data, group, strict=True):
                writer.writerow([LABELS[row["label"]], MODELS[model], row["GT"], row["TP"], row["FP"],
                                 row["FN"], *(pct(row[m])+"%" for m in METRICS)])
    lines = [
        f"# Сравнение на VeHiDE · {count} изображений",
        "",
        f"В выборке {groups[-1][0]['GT']} размеченных повреждений. Метрики даны в процентах. "
        "При усреднении все семь классов имеют одинаковый вес.",
        "",
        "| Модель | Precision | Recall | mAP@50 | mAP@50–90 | TP | FP | FN |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, row in zip(data, groups[-1]):
        lines.append("| " + " | ".join([MODELS[model], *(pct(row[m]) for m in METRICS),
            str(row["TP"]), str(row["FP"]), str(row["FN"])]) + " |")
    for m in ("AP50", "AP50_90", "precision", "recall"):
        lines.extend(["", f"## {METRICS[m]}", "",
            "| Класс | Объекты | DINO исходная | DINO дообученная | YOLOv10s Transfer | Прирост DINO, п. п. |",
            "|:---|---:|---:|---:|---:|---:|"])
        for group in groups:
            values = [row[m] for row in group]
            cells = [LABELS[group[0]["label"]], str(group[0]["GT"])]
            cells += [f"**{pct(v)}**" if v == max(values) else pct(v) for v in values]
            cells.append(f"{100*(values[1]-values[0]):+.2f}".replace(".", ","))
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Методика", "",
        "Исходная Grounding DINO Base применена без обучения на VeHiDE. Вторая версия прошла "
        "пять эпох, лучшая эпоха — пятая. В обеих версиях совпадают запросы, порядок изображений, "
        "размер батча 2 и параметры изменения размера 512/640. Для фар используется единая фраза "
        "`broken headlight or taillight`. YOLOv10s Transfer оценена с лучшими весами за 50 эпох "
        "при imgsz=640.", "",
        "Оценка по рамкам через pycocotools. Для precision и recall порог уверенности 0,25 и IoU 0,50. "
        "Для AP учтены и менее уверенные предсказания, до 100 на класс и изображение после NMS "
        "с порогом 0,50. AP@50–90 усредняет девять порогов IoU с шагом 0,05. "
        "TP — верные обнаружения, FP — ложные срабатывания, FN — пропуски.", "",
        "Обе дообученные модели выбирались по валидации VeHiDE. Оценка на этой же выборке "
        "может быть оптимистичной. Подвыборка из 300 снимков входит в полную валидацию."])
    (OUT / f"{name}.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def compare(gt):
    OUT.mkdir(exist_ok=True)
    sample = read(GT)
    ids = sample_ids(gt, sample)
    full, small = {}, {}
    for model, path in FILES.items():
        subset = CACHE / f"{model}_300.jsonl"
        extract_subset(path, subset, ids)
        full[model] = score_predictions(TRUTH, path)
        small[model] = score_predictions(GT, subset)
        print(model, full[model][-1], small[model][-1], flush=True)
    check_results(full["tuned"], RUN / "val_per_class.csv", "tuned")
    # Repeated GPU inference may change ordering of low-confidence boxes.
    check_results(small["transfer"], ROOT / "yolov10_vs_grounding_dino/comparison.csv", "transfer", ap_tol=0.0001)
    save_tables(full, "validation", len(gt["images"]))
    save_tables(small, "sample_300", len(sample["images"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    gt, status, experiment = read(TRUTH), read(RUN / "status.json"), read(RUN / "experiment.json")
    if (status["phase"] != "completed" or status["best_epoch"] != status["epochs"]
            or experiment["settings"]["smoke"]):
        raise ValueError("Saved final predictions must be from the best full epoch")
    if not args.metrics_only:
        predict_zero(gt, experiment)
        predict(CHECKPOINTS["transfer"], FILES["transfer"], gt)
    if not args.predict_only:
        compare(gt)


if __name__ == "__main__":
    main()
