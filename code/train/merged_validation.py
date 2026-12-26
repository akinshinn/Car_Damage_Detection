"""Shared validation set and cached inference for compare_yolov10_dino_merged.ipynb."""
import csv
import gc
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import yaml
from PIL import Image

from damage_predict import CHECKPOINTS, DINOS, MERGED, NAMES, ROOT, check, read, save, sha
from grounding_dino_vehide import MAX_DET, NMS_IOU, detections
from damage_metrics import THREE, RU, aggregate, measure, resample

PROJECT = ROOT.parent
RUN = PROJECT / "runs/vehide_merged/yolov10s_from_vehide_best_50e_seed42"
OUT = PROJECT / "runs/vehide_comparison/merged_val"
CACHE = OUT / "predictions"
WEIGHTS = {
    "merged": RUN / "YOLOv10s/weights/best.pt",
    "previous": CHECKPOINTS["transfer"],
    "dino7": DINOS["dino7"] / "best/model.safetensors",
    "dino3": DINOS["dino3"] / "best/model.safetensors",
}
TITLES = {"merged": "YOLOv10s · объединённый", "previous": "YOLOv10s · VehiDE",
          "dino7": "DINO · 7 классов", "dino3": "DINO · 3 класса"}
SOURCES = {"vehide": "VehiDE", "cardd": "CarDD", "cpd": "CPD / car dent"}
BATCH = 8


def validation():
    """Use the exact file list from training. Check images and annotations before inference."""
    exp = read(RUN / "experiment.json")
    cfg = yaml.safe_load((RUN / "train_data.yaml").read_bytes())
    status = read(RUN / "status.json")
    check(status["status"] == "completed" and status["epoch"] == exp["epochs"] == 50, status)
    check(cfg["names"] == dict(enumerate(NAMES)) and cfg["nc"] == 7, cfg["names"])
    check(Path(cfg["val"]) == RUN/"val.txt" and Path(cfg["path"]) == MERGED, "Wrong validation root")
    check(sha(WEIGHTS["previous"]) == exp["initial_weights_sha256"], "Wrong previous best.pt")
    manifest = MERGED/"audit/manifest.csv"
    for p, key in [(RUN/"val.txt", "val_sha256"), (manifest, "manifest_sha256"),
                   (RUN/"train_data.yaml", "yaml_sha256")]:
        check(sha(p) == exp[key], f"File has changed since training: {p}")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        records = {MERGED/r["image"]: r for r in csv.DictReader(f) if r["split"] == "val"}
    paths = [Path(s) for s in (RUN/"val.txt").read_text(encoding="utf-8").splitlines() if s]
    check(len(paths) == len(set(paths)) == 3109 and set(paths) <= records.keys(), "Unexpected val.txt")
    check(len({records[p]["sha256"] for p in paths}) == len(paths), "Repeated validation photo")

    def inspect(item):
        i, path = item
        row = records[path]
        check(sha(path) == row["sha256"], path)
        with Image.open(path) as im:
            w, h = im.size
        check((w,h) == (int(row["width"]),int(row["height"])), path)
        image = dict(id=i, file_name=path.name, width=w, height=h, source=row["source"])
        label = MERGED/"labels/val"/(path.stem+".txt")
        annotations = []
        for line in label.read_text(encoding="ascii").splitlines():
            code, *values = line.split()
            cx, cy, dx, dy = map(float, values)
            check(int(code) in range(7) and dx > 0 and dy > 0 and
                  0 <= cx-dx/2+1e-9 and cx+dx/2 <= 1+1e-9 and
                  0 <= cy-dy/2+1e-9 and cy+dy/2 <= 1+1e-9, label)
            bbox = [(cx-dx/2)*w, (cy-dy/2)*h, dx*w, dy*h]
            annotations.append(dict(image_id=i, category_id=int(code)+1, bbox=bbox,
                                    area=bbox[2]*bbox[3], iscrowd=0))
        check(len(annotations)==int(row["boxes"]) and
              {a["category_id"]-1 for a in annotations} == set(map(int,row["classes"].split())), label)
        return image, annotations

    images, annotations = [], []
    with ThreadPoolExecutor(8) as pool:
        for image, objects in pool.map(inspect, enumerate(paths,1)):
            images.append(image)
            for obj in objects:
                annotations.append(dict(id=len(annotations)+1, **obj))
    check(len(annotations)==8423, "Unexpected annotation count")
    gt = dict(images=images, annotations=annotations, categories=[dict(id=i+1,name=n) for i,n in enumerate(NAMES)])
    CACHE.mkdir(exist_ok=True, parents=True)
    save(OUT/"ground_truth.json",gt)
    print(f"Кадры — {len(images)}, рамки — {len(annotations)}", flush=True)
    return gt


def dino_settings(key):
    run = DINOS[key]
    exp = read(run / "experiment.json")
    status = read(run / "status.json")
    check(status["phase"] == "completed" and not exp["settings"]["smoke"], run)
    names = THREE if key == "dino3" else NAMES
    prompts = read(run/"best/classes.json")
    check(exp["classes"] == names and exp["caption"] == ". ".join(prompts[c] for c in names)+".", key)
    return exp


def detector(key):
    """Both backends emit COCO xywh boxes, using the same global category IDs."""
    if key in DINOS:
        from train.grounding_dino_training import Config, load_base
        exp = dino_settings(key)
        cfg = Config(**exp["settings"])
        check(cfg.caption == exp["caption"] and list(cfg.class_names) == exp["classes"], key)
        model, processor, groups = load_base(cfg, DINOS[key]/"best")
        model.eval()
        remap = {i+1:NAMES.index(c)+1 for i,c in enumerate(cfg.class_names)}

        def predict(rgb, images):
            inputs = processor(images=rgb, text=[cfg.caption]*len(rgb), return_tensors="pt").to("cuda")
            output = model(**inputs)
            for i, im in enumerate(images):
                single = SimpleNamespace(logits=output.logits[i:i+1], pred_boxes=output.pred_boxes[i:i+1])
                yield [dict(d, category_id=remap[d["category_id"]]) for d in detections(single, groups, im)]
    else:
        from ultralytics import YOLO
        model = YOLO(str(WEIGHTS[key]), task="detect")
        check(model.names == dict(enumerate(NAMES)), model.names)

        def predict(rgb, images):
            results = model.predict(source=rgb, imgsz=640, rect=False, conf=0.0, iou=NMS_IOU,
                                    max_det=300, device=0, verbose=False, save=False)
            for r, im in zip(results, images, strict=True):
                check(r.orig_shape == (im["height"], im["width"]), im)
                counts, boxes = Counter(), []
                for x,y,x2,y2,score,cls in sorted(r.boxes.data.tolist(), key=lambda b:-b[4]):
                    if x2>x and y2>y and counts[cls]<MAX_DET:
                        boxes.append(dict(image_id=im["id"], category_id=int(cls)+1,
                                          bbox=[x,y,x2-x,y2-y],score=score))
                        counts[cls]+=1
                yield boxes
    return predict


def signature(key, gt):
    code = Path(__file__).read_text(encoding="utf8").split("# Metrics section")[0]
    return dict(weights=sha(WEIGHTS[key]), data=hashlib.sha256(json.dumps(gt).encode()).hexdigest(),
                inference=hashlib.sha256(code.encode()).hexdigest(), batch=BATCH, max_det=MAX_DET,
                nms=NMS_IOU, experiment=dino_settings(key) if key in DINOS else None)


def infer(key, gt, refresh=False):
    import torch
    from tqdm import tqdm
    path, meta = CACHE/f"{key}.jsonl", CACHE/f"{key}.json"
    token = signature(key,gt)
    if not refresh and path.is_file() and meta.is_file():
        saved = read(meta)
        if saved["signature"] == token and saved["sha256"] == sha(path):
            print(TITLES[key], "· проверенный кэш", flush=True)
            return path
    check(torch.cuda.is_available(), "Для первого запуска нужно ядро .venv-yolo с CUDA.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    predict = detector(key)
    images = gt["images"]

    def load(im):
        with Image.open(MERGED/"images/val"/im["file_name"]) as f:
            return f.convert("RGB")

    tmp = path.with_suffix(".tmp")
    with torch.inference_mode(), tmp.open("w",encoding="utf-8") as f, ThreadPoolExecutor(4) as pool:
        for start in tqdm(range(0,len(images),BATCH), desc=TITLES[key], mininterval=6):
            batch=images[start:start+BATCH]
            rgb=list(pool.map(load,batch))
            for im, boxes in zip(batch,predict(rgb,batch),strict=True):
                print(json.dumps(dict(image_id=im["id"], detections=boxes)),file=f)
    tmp.replace(path)
    save(meta,dict(signature=token,sha256=sha(path)))
    del predict
    gc.collect()
    torch.cuda.empty_cache()
    return path

# Metrics section

def load_predictions(key, gt, *, cache=None, token=None):
    """Refuse incomplete runs, wrong class IDs, stale data and mismatched boxes."""
    cache = CACHE if cache is None else cache
    meta = read(cache / f"{key}.json")
    path = cache / f"{key}.jsonl"
    expected = signature(key, gt) if token is None else token
    check(meta["signature"] == expected and meta["sha256"] == sha(path), path)
    allowed = {NAMES.index(c)+1 for c in (THREE if key=="dino3" else NAMES)}
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line, im in zip(stream, gt["images"], strict=True):
            row = json.loads(line)
            check(row["image_id"] == im["id"], im)
            counts = Counter()
            for box in row["detections"]:
                cid = box["category_id"]
                counts[cid] += 1
                check(box["image_id"] == im["id"] and cid in allowed and counts[cid]<=MAX_DET, box)
                x,y,w,h = box["bbox"]
                check(0 <= box["score"] <= 1 and w>0 and h>0 and x>=-.001 and y>=-.001 and
                      x+w<=im["width"]+.001 and y+h<=im["height"]+.001, box)
                rows.append(box)
    return rows


def image_auc(rows, counts, confidences, mask=slice(None)):
    """One-vs-rest AUC for class presence, using one confidence per image."""
    import numpy as np
    from train.validation_bootstrap import weighted_auc

    weights = np.ones((1, len(next(iter(confidences.values()))[mask])), dtype=np.int32)
    for name, row in rows.items():
        hits = counts[name][mask]
        present = hits[:, 0] + hits[:, 2] > 0
        row["ROC_AUC"] = float(weighted_auc(weights, present, confidences[name][mask])[0])


def aggregate_with_auc(rows, classes):
    return dict(aggregate(rows, classes),
                ROC_AUC=sum(rows[c]["ROC_AUC"] for c in classes) / len(classes))


def score(key, gt, ranks=None, *, predictions=None, include_sources=True):
    """One pass of COCOeval for all supported classes. Also report comparable source slices."""
    from contextlib import redirect_stdout
    import io
    import numpy as np
    from grounding_dino_vehide import THRESHOLD

    names = THREE if key=="dino3" else NAMES
    pred = load_predictions(key, gt) if predictions is None else predictions
    with redirect_stdout(io.StringIO()):
        callback = None
        if ranks is not None:
            from train.merged_statistics import capture
            callback = lambda *args: capture(ranks, key, *args)
        raw, counts, images = measure(gt, pred, names, on_evaluated=callback)
    check(images == gt["images"], key)
    image_index = {im["id"]: i for i, im in enumerate(images)}
    category_names = {item["id"]: item["name"] for item in gt["categories"]}
    confidences = {c: np.zeros(len(images)) for c in names}
    above_threshold = Counter()
    for d in pred:
        c = category_names[d["category_id"]]
        i = image_index[d["image_id"]]
        confidences[c][i] = max(confidences[c][i], d["score"])
        if d["score"] >= THRESHOLD:
            above_threshold[c] += 1
    image_auc(raw, counts, confidences)
    for c in names:
        # Every above-threshold prediction must be counted exactly once.
        cid = NAMES.index(c)+1
        check(raw[c]["TP"]+raw[c]["FP"] == above_threshold[c], (key,c))
        check(raw[c]["GT"] == sum(a["category_id"]==cid for a in gt["annotations"]), (key,c))
        if ranks is not None:
            ranks[key, c] = (*ranks[key, c], confidences[c])
    if not include_sources:
        return raw, counts, {}
    # Only dents and scratches have positive labels in every source and every model.
    common = THREE[:2]
    ids = {NAMES.index(c)+1 for c in common}
    selected = [d for d in pred if d["category_id"] in ids]
    by_source = {}
    for source in SOURCES:
        with redirect_stdout(io.StringIO()):
            rows, subset, group = measure(gt, selected, common, prefix=source+"_")
        mask = np.array([im["source"]==source for im in images])
        check(len(group)==mask.sum() and all(np.array_equal(counts[c][mask],subset[c]) for c in common),
              f"Source mismatch: {key}/{source}")
        image_auc(rows, counts, confidences, mask)
        by_source[source] = dict(images=len(group), **aggregate_with_auc(rows, common))
    print(TITLES[key], "· все кадры учтены", flush=True)
    return raw, counts, by_source


def tables(scores):
    """Macro average over classes and paired confidence intervals by photo."""
    import pandas as pd
    overall, detail, domains, intervals = [], [], [], []
    for key, (raw, hits, by_source) in scores.items():
        for c, row in raw.items():
            detail.append(dict(model=key, name=c, label=RU[c], **row))
        for source,row in by_source.items():
            domains.append(dict(model=key, source=source, **row))
        for classes in (NAMES, THREE):
            if not set(classes) <= raw.keys():
                continue
            avg = aggregate_with_auc(raw, classes)
            overall.append(dict(group=len(classes),model=key,**avg))
            if key != "merged":
                base, base_hits, _ = scores["merged"]
                ref = aggregate_with_auc(base, classes)
                lo, hi = resample(base_hits, hits, classes, repeats=2000)
                intervals.append(dict(group=len(classes), reference=key,
                                      delta_AP50=ref["AP50"]-avg["AP50"],
                                      delta_AP50_95=ref["AP50_95"]-avg["AP50_95"],
                                      delta_ROC_AUC=ref["ROC_AUC"]-avg["ROC_AUC"],
                                      delta_F1=ref["F1"]-avg["F1"], F1_low=lo, F1_high=hi))
    result = {}
    for name, rows in (("summary",overall),("per_class",detail),("sources",domains),("paired",intervals)):
        result[name] = pd.DataFrame(rows)
        result[name].to_csv(OUT/f"{name}.csv", index=False, encoding="utf-8-sig")
    return result

