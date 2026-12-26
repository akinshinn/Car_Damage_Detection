"""Zero-shot Grounding DINO evaluation on the VehiDE validation split.

From code/ in PowerShell, using the project's existing CUDA environment:
    ../.venv-yolo/Scripts/python.exe -m pip install --target .dino-packages --no-deps -r requirements-grounding-dino.txt
    ../.venv-yolo/Scripts/python.exe grounding_dino_vehide.py
    ../.venv-yolo/Scripts/python.exe grounding_dino_vehide.py --metrics-only
"""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".dino-packages"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
MODEL_ID = "IDEA-Research/grounding-dino-base"
REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
MODEL_DIR = ROOT / ".cache" / "grounding-dino-base"
DATA = ROOT.parent / "datasets" / "vehide" / "yolo_detection"
PROMPTS = {
    "mat_bo_phan": ["missing car part"],
    "rach": ["tear"],
    "mop_lom": ["dent"],
    "tray_son": ["scratch"],
    "vo_kinh": ["shattered glass"],
    "thung": ["hole"],
    "be_den": ["broken headlight", "broken taillight"],
}
# VeHiDE categories in report.pdf, tables 1 and 2, with visual cues for grounding.
# One phrase per label. Periods separate classes in the model input.
DETAILED_PHRASES = {
    "mat_bo_phan": "missing exterior car part leaving an empty mounting space or exposed fasteners",
    "rach": "tear in a car panel or bumper with jagged edges pulled apart along a split",
    "mop_lom": "dent in a body panel with an inward depression or crease that distorts reflections",
    "tray_son": "scratch in automotive paint visible as a thin line or a cluster of parallel scuff marks",
    "vo_kinh": "shattered windshield or window glass with a web of fractures or missing glass fragments",
    "thung": "puncture hole through a body panel or bumper with a visible opening and damaged rim",
    "be_den": "broken headlight or taillight with a fractured lens or exposed internal reflector",
}
THRESHOLD = 0.25
NMS_IOU = 0.5
IOUS = np.linspace(0.5, 0.9, 9)
MAX_DET = 100


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_DIR, allow_patterns=[
        "*.json", "vocab.txt", "model.safetensors"
    ])


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sample_data(data, count, seed):
    names = yaml.safe_load((data / "vehide.yaml").read_text(encoding="utf-8"))["names"]
    if names != dict(enumerate(PROMPTS)):
        raise ValueError(f"Unexpected VehiDE class order: {names}")
    files = sorted(Path(s).name for s in (data / "val.txt").read_text().splitlines() if s)
    if len(files) != len(set(files)) or not 0 < count <= len(files):
        raise ValueError("Check validation filenames and requested sample size")
    rng = random.Random(seed)
    chosen = rng.sample(files, count)
    remaining = sorted(set(files) - set(chosen))
    images, annotations, excluded = [], [], []
    for i, name in enumerate(chosen, 1):
        while True:
            try:
                with Image.open(data / "images" / "val" / name) as image:
                    image.load()
                    w, h = image.size
                break
            except OSError as error:
                if not remaining:
                    raise
                replacement = remaining.pop(rng.randrange(len(remaining)))
                excluded.append(dict(file=name, reason=str(error), replacement=replacement))
                print(f"Replacing {name} with {replacement}: {error}")
                name = replacement
        images.append(dict(id=i, file_name=name, width=w, height=h))
        labels = data / "labels" / "val" / Path(name).with_suffix(".txt")
        for line in labels.read_text().splitlines():
            cls, *coords = line.split()
            x, y, bw, bh = map(float, coords)
            if int(cls) not in names or bw <= 0 or bh <= 0:
                raise ValueError(f"Bad box in {labels}: {line}")
            bbox = [(x - bw/2)*w, (y - bh/2)*h, bw*w, bh*h]
            annotations.append(dict(id=len(annotations)+1, image_id=i, category_id=int(cls)+1,
                                    bbox=bbox, area=bbox[2]*bbox[3], iscrowd=0))
    categories = [dict(id=i+1, name=name) for i, name in names.items()]
    return dict(images=images, annotations=annotations, categories=categories), excluded


def token_groups(tokenizer, ids, prompts=PROMPTS):
    """Map each prompt's content tokens to a VehiDE class, skipping punctuation."""
    pos = 1  # [CLS]
    groups = []
    for phrases in prompts.values():
        group = []
        for phrase in phrases:
            tokens = tokenizer.encode(phrase, add_special_tokens=False)
            end = pos + len(tokens)
            if ids[pos:end] != tokens or ids[end] != tokenizer.convert_tokens_to_ids("."):
                raise ValueError(f"Token alignment failed for {phrase}")
            group.extend(range(pos, end))
            pos = end + 1
        groups.append(group)
    return groups


def detections(output, groups, image):
    import torch
    from torchvision.ops import batched_nms, box_convert, clip_boxes_to_image

    # Assign one class per query using its most confident phrase token.
    prob = output.logits[0].float().sigmoid().cpu()
    scores, classes = torch.stack([prob[:, g].amax(1) for g in groups], dim=1).max(1)
    w, h = image["width"], image["height"]
    boxes = box_convert(output.pred_boxes[0].float().cpu(), "cxcywh", "xyxy")
    boxes = clip_boxes_to_image(boxes * torch.tensor([w, h, w, h]), (h, w))
    valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
    boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
    keep = batched_nms(boxes, scores, classes, NMS_IOU)
    xywh = box_convert(boxes, "xyxy", "xywh")
    for cls in range(len(groups)):
        for j in keep[classes[keep] == cls][:MAX_DET].tolist():
            yield dict(image_id=image["id"], category_id=cls+1, bbox=xywh[j].tolist(),
                       score=scores[j].item())


def predict(data, images, path, resume, prompts=PROMPTS):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    required = ("model.safetensors", "config.json", "preprocessor_config.json",
                "tokenizer_config.json", "vocab.txt", "tokenizer.json", "special_tokens_map.json")
    if not all((MODEL_DIR / name).is_file() for name in required):
        download()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True
    ).eval().to(device)
    print(MODEL_ID, torch.cuda.get_device_name() if device == "cuda" else device)
    caption = ". ".join(p for phrases in prompts.values() for p in phrases) + "."
    if len(processor.tokenizer.encode(caption)) > model.config.max_text_len:
        raise ValueError("Prompt exceeds the Grounding DINO token limit")
    with torch.inference_mode(), path.open("a" if resume else "w", encoding="utf-8") as stream:
        for image in images:
            with Image.open(data / "images" / "val" / image["file_name"]) as source:
                inputs = processor(images=source.convert("RGB"), text=caption, return_tensors="pt")
            groups = token_groups(processor.tokenizer, inputs.input_ids[0].tolist(), prompts)
            output = model(**inputs.to(device))
            boxes = list(detections(output, groups, image))
            print(json.dumps(dict(image_id=image["id"], detections=boxes)), file=stream, flush=True)
            if image["id"] == 1 or image["id"] % 25 == 0:
                print(f'{image["id"]}/{images[-1]["id"]}', flush=True)


def write_report(out, rows, run):
    lines = [
        "# Grounding DINO Base на VeHiDE",
        "",
        f"Валидационная выборка из {run['count']} изображений без повторов, seed = {run['seed']}. "
        "Модель применена без дообучения. Все метрики приведены в процентах.",
        "",
        "| Класс | Объекты | TP | FP | FN | Precision | Recall | AP@50 | AP@50–90 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        name = row["label"] if row["label"] != "macro" else "**Итого / среднее по классам**"
        metrics = [row[key] for key in ("precision", "recall", "AP50", "AP50_90")]
        cells = ["—" if v is None else f"{100*v:.3f}".replace(".", ",") for v in metrics]
        lines.append(f"| {name} | {row['GT']} | {row['TP']} | {row['FP']} | {row['FN']} | "
                     + " | ".join(cells) + " |")
    lines.extend([
        "",
        f"Precision и recall рассчитаны при IoU ≥ 0,50 и уверенности ≥ {THRESHOLD:.2f}. "
        "При отсутствии предсказаний precision принят равным нулю.",
        "",
        "AP рассчитана с помощью pycocotools по рамкам без отсечения по уверенности, "
        "с интерполяцией по 101 уровню полноты. AP@50–90 усредняет девять значений "
        "при IoU от 0,50 до 0,90 с шагом 0,05. Итоговая строка содержит суммы счётчиков "
        "и средние метрики с одинаковым весом для каждого представленного класса (mAP для AP).",
        "",
        "Для каждой рамки выбран класс с максимальной вероятностью среди токенов его запроса. "
        f"Подавление пересекающихся рамок выполнено отдельно по классам при IoU {run['nms_iou']}. "
        f"Сохранено до {run['max_det_per_class']} рамок каждого класса на изображение.",
        "",
        "Параметры и запросы сохранены в [run.json](run.json), выборка и разметка в "
        "[ground_truth.json](ground_truth.json), предсказания в [predictions.jsonl](predictions.jsonl). "
        "В [metrics.csv](metrics.csv) метрики записаны в долях единицы.",
    ])
    for item in run.get("excluded", []):
        lines.append(f"\nПовреждённый файл `{item['file']}` заменён случайным изображением "
                     f"`{item['replacement']}` из оставшейся части валидационной выборки.")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_predictions(ground_truth, prediction_file):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(ground_truth))
    with prediction_file.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if [r["image_id"] for r in records] != gt.getImgIds():
        raise ValueError("Incomplete predictions or wrong image order")
    predictions = [d for record in records for d in record["detections"]]
    dt = gt.loadRes(predictions) if predictions else COCO()
    metric = COCOeval(gt, dt, "bbox")
    metric.params.iouThrs = IOUS
    metric.params.maxDets = [MAX_DET]
    metric.params.areaRng = [metric.params.areaRng[0]]
    metric.params.areaRngLbl = ["all"]
    metric.evaluate()
    metric.accumulate()
    rows = []
    for k, cat in enumerate(metric.params.catIds):
        # COCO greedy matching runs in descending score order, so taking
        # the prefix above the threshold preserves all matches in that prefix.
        tp = fp = n = 0
        for item in metric.evalImgs:
            if item is None or item["category_id"] != cat:
                continue
            n += int((item["gtIgnore"] == 0).sum())
            selected = (np.asarray(item["dtScores"]) >= THRESHOLD) & ~item["dtIgnore"][0]
            hits = item["dtMatches"][0] > 0
            tp += int((selected & hits).sum())
            fp += int((selected & ~hits).sum())
        ap = metric.eval["precision"][:, :, k, 0, 0]
        rows.append(dict(label=gt.cats[cat]["name"], GT=n, TP=tp, FP=fp, FN=n-tp,
                         precision=tp/max(1, tp+fp), recall=tp/n if n else None,
                         AP50=float(ap[0].mean()) if n else None,
                         AP50_90=float(ap.mean()) if n else None))
    summary = dict(label="macro")
    for key in ("GT", "TP", "FP", "FN"):
        summary[key] = sum(row[key] for row in rows)
    for key in ("precision", "recall", "AP50", "AP50_90"):
        summary[key] = float(np.mean([row[key] for row in rows if row["GT"]]))
    return [*rows, summary]


def evaluate(out):
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    rows = score_predictions(out / "ground_truth.json", out / "predictions.jsonl")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            print(row)
    write_report(out, rows, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--detailed", action="store_true", help="Use extended VeHiDE damage descriptions")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metrics-only", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    prompts = {key: [DETAILED_PHRASES[key]] for key in PROMPTS} if args.detailed else PROMPTS
    out = args.out or ROOT / ("grounding_dino_results_detailed" if args.detailed else "grounding_dino_results")
    out.mkdir(exist_ok=True, parents=True)
    if not args.metrics_only:
        gt, excluded = sample_data(args.data, args.count, args.seed)
        run = dict(model=MODEL_ID, revision=REVISION, split="val",
                   seed=args.seed, count=args.count, prompts=prompts, nms_iou=NMS_IOU,
                   confidence=THRESHOLD, iou_thresholds=IOUS.tolist(), max_det_per_class=MAX_DET)
        path = out / "predictions.jsonl"
        done = 0
        if args.resume:
            old = json.loads((out / "run.json").read_text(encoding="utf-8"))
            previous = json.loads((out / "ground_truth.json").read_text(encoding="utf-8"))
            with path.open(encoding="utf-8") as stream:
                ids = [json.loads(line)["image_id"] for line in stream]
            done = len(ids)
            if (any(old[key] != value for key, value in run.items())
                    or ids != list(range(1, done+1))
                    or previous["images"][:done] != gt["images"][:done]):
                raise ValueError("Existing predictions do not match this run")
        write_json(out / "ground_truth.json", gt)
        write_json(out / "run.json", dict(run, excluded=excluded))
        if done < args.count:
            predict(args.data, gt["images"][done:], path, args.resume, prompts)
    evaluate(out)


if __name__ == "__main__":
    main()
