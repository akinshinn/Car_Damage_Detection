"""Evaluate both YOLOv10s stages on the original VehiDE validation split."""
import csv
import hashlib
import inspect
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from PIL import Image

from train import merged_validation as mv


BASELINE = mv.WEIGHTS["previous"].parents[2]
DATA_YAML = Path(mv.read(BASELINE / "experiment.json")["data_yaml"])
DATA = Path(yaml.safe_load(DATA_YAML.read_bytes())["path"])
OUT = mv.PROJECT / "runs/vehide_comparison/vehide_val"
CACHE = OUT / "predictions"


def matched_validation():
    """Use images actually evaluated by the original run, excluding train duplicates."""
    files = mv.read(BASELINE / "bootstrap/validation_images.json")["images"]
    cfg = yaml.safe_load(DATA_YAML.read_bytes())
    mv.check(cfg["names"] == dict(enumerate(mv.NAMES)), "Unexpected VehiDE class order")
    listed = [Path(p) for p in (DATA / cfg["val"]).read_text(encoding="utf-8").splitlines() if p]
    valid = set(files)
    images = {p.name: p for p in listed if p.name in valid}
    report = mv.read(BASELINE / "loader_report.json")["splits"]
    mv.check(len(images) == len(files) == len(valid) == report["val"]["loaded_images"],
             "The original VehiDE validation list has changed")
    merged_experiment = mv.read(mv.RUN / "experiment.json")
    merged_manifest = mv.MERGED / "audit/manifest.csv"
    mv.check(mv.sha(merged_manifest) == merged_experiment["manifest_sha256"], merged_manifest)
    mv.check(mv.sha(mv.WEIGHTS["previous"]) == merged_experiment["initial_weights_sha256"],
             "Unexpected starting weights for the second stage")
    with merged_manifest.open(encoding="utf-8-sig", newline="") as stream:
        train_hashes = {r["sha256"] for r in csv.DictReader(stream) if r["split"] == "train"}
    val_sizes = {p.stat().st_size for p in images.values()}
    train = [Path(p) for p in (DATA / cfg["train"]).read_text(encoding="utf-8").splitlines() if p]
    skipped_train = set(report["train"]["excluded_images"])
    candidates = [p for p in train if p.name not in skipped_train and p.stat().st_size in val_sizes]
    with ThreadPoolExecutor(8) as pool:
        val_hashes = dict(zip(images, pool.map(mv.sha, images.values()), strict=True))
        train_hashes.update(pool.map(mv.sha, candidates))
    excluded = sorted(name for name, digest in val_hashes.items() if digest in train_hashes)
    retained = {name: val_hashes[name] for name in sorted(images) if name not in excluded}
    return retained, excluded


def ground_truth(retained):
    """Build COCO boxes from the original YOLO validation labels."""
    images, annotations = [], []
    for image_id, name in enumerate(retained, 1):
        with Image.open(DATA / "images/val" / name) as photo:
            mv.check(photo.getexif().get(274, 1) == 1, name)
            w, h = photo.size
        images.append(dict(id=image_id, file_name=name, width=w, height=h, source="vehide"))
        label = DATA / "labels/val" / (Path(name).stem + ".txt")
        for row in label.read_text(encoding="utf-8").splitlines():
            cid, x, y, bw, bh = map(float, row.split())
            bbox = [(x-bw/2)*w, (y-bh/2)*h, bw*w, bh*h]
            annotations.append(dict(id=len(annotations)+1, image_id=image_id, category_id=int(cid)+1,
                                    bbox=bbox, area=bbox[2]*bbox[3], iscrowd=0))
    return dict(images=images, annotations=annotations,
                categories=[dict(id=i, name=c) for i, c in enumerate(mv.NAMES, 1)])


def yolo_detector(weights):
    """Emit the same per-class-limited COCO boxes as the existing YOLO comparison."""
    from grounding_dino_vehide import MAX_DET, NMS_IOU
    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")
    mv.check(model.names == dict(enumerate(mv.NAMES)), model.names)

    def predict(rgb, images):
        results = model.predict(source=rgb, imgsz=640, rect=False, conf=0.0, iou=NMS_IOU,
                                max_det=300, device=0, verbose=False, save=False)
        for result, im in zip(results, images, strict=True):
            mv.check(result.orig_shape == (im["height"], im["width"]), im["file_name"])
            counts, boxes = Counter(), []
            for x, y, x2, y2, score, cls in sorted(result.boxes.data.tolist(), key=lambda b: -b[4]):
                if x2 > x and y2 > y and counts[cls] < MAX_DET:
                    boxes.append(dict(image_id=im["id"], category_id=int(cls)+1,
                                      bbox=[x, y, x2-x, y2-y], score=score))
                    counts[cls] += 1
            yield boxes

    return predict


def infer(key, gt, retained, *, weights=None, image_dir=None, cache=None):
    """Reuse verified predictions or run the same detector as the merged comparison."""
    import torch
    from tqdm import tqdm

    cache = CACHE if cache is None else cache
    image_dir = DATA / "images/val" if image_dir is None else image_dir
    cache.mkdir(parents=True, exist_ok=True)
    path, meta = cache / f"{key}.jsonl", cache / f"{key}.json"
    if weights is None:
        signature = mv.signature(key, gt)
    else:
        signature = dict(weights=mv.sha(weights),
                         data=hashlib.sha256(json.dumps(gt).encode()).hexdigest(),
                         inference=hashlib.sha256(inspect.getsource(yolo_detector).encode()).hexdigest(),
                         batch=mv.BATCH, max_det=mv.MAX_DET, nms=mv.NMS_IOU)
    signature["images"] = list(retained.values())
    title = mv.TITLES.get(key, "YOLOv10s · Total")
    if path.is_file() and meta.is_file():
        saved = mv.read(meta)
        if saved["signature"] == signature and saved["sha256"] == mv.sha(path):
            print(title, "· проверенный кэш", flush=True)
            return mv.load_predictions(key, gt, cache=cache, token=signature)
    mv.check(torch.cuda.is_available(), "Для первого расчёта требуется ядро .venv-yolo с CUDA.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    predict = mv.detector(key) if weights is None else yolo_detector(weights)
    images = gt["images"]

    def load(im):
        with Image.open(image_dir / im["file_name"]) as photo:
            return photo.convert("RGB")

    tmp = path.with_suffix(".tmp")
    with torch.inference_mode(), tmp.open("w", encoding="utf-8") as stream, ThreadPoolExecutor(4) as pool:
        for start in tqdm(range(0, len(images), mv.BATCH), desc=title, mininterval=5):
            batch = images[start:start + mv.BATCH]
            rgb = list(pool.map(load, batch))
            for im, boxes in zip(batch, predict(rgb, batch), strict=True):
                print(json.dumps(dict(image_id=im["id"], detections=boxes)), file=stream)
    tmp.replace(path)
    mv.save(meta, dict(signature=signature, sha256=mv.sha(path)))
    del predict
    torch.cuda.empty_cache()
    return mv.load_predictions(key, gt, cache=cache, token=signature)
