"""Инференс локальных детекторов без обучения. См. damage_benchmark_results/README.md."""
import argparse
import gc
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from grounding_dino_vehide import DATA, ROOT, MAX_DET, PROMPTS, detections
from compare_grounding_dino_yolov10 import CHECKPOINTS

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
MERGED = DATA.parents[1] / "vehide_merged_yolo"
CACHE = ROOT / ".cache" / "damage_benchmark"
OUT = ROOT / "damage_benchmark_results"
RUN = ROOT / "runs" / "grounding_dino_base"
DINOS = {"dino3": RUN / "vehide_3classes_8epochs_seed42_detailed",
         "dino7": RUN / "vehide_base_seed42"}
NAMES = list(PROMPTS)
MODELS = ("yolo", "dino3", "dino7")
VAL = DINOS["dino7"] / "val_ground_truth.json"
TEST = CACHE / "test_ground_truth.json"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def test_data():
    """Конвертируем YOLO в COCO. Включаем и кадры без искомого повреждения."""
    names = yaml.safe_load((MERGED / "data.yaml").read_bytes())["names"]
    check(names == dict(enumerate(NAMES)), names)
    images, annotations = [], []
    for i, path in enumerate(sorted((MERGED / "images/test").glob("*")), 1):
        with Image.open(path) as im:
            w, h = im.size
        images.append(dict(id=i, file_name=path.name, width=w, height=h))
        label = MERGED / "labels/test" / (path.stem + ".txt")
        for line in label.read_text().splitlines():
            cls, cx, cy, bw, bh = line.split()
            x, y, dx, dy = map(float, (cx, cy, bw, bh))
            check(int(cls) in names and dx > 0 and dy > 0, label)
            box = [(x-dx/2)*w, (y-dy/2)*h, dx*w, dy*h]
            annotations.append(dict(id=len(annotations)+1, image_id=i, category_id=int(cls)+1,
                                    bbox=box, area=box[2]*box[3], iscrowd=0))
    ref = read(MERGED / "audit/summary.json")["split"]["test"]
    check((len(images), len(annotations)) == (ref["images"], ref["boxes"]), "Incomplete test split")
    return dict(images=images, annotations=annotations,
                categories=[dict(id=k+1, name=v) for k, v in names.items()])


def setup(key):
    """Обе обёртки принимают RGB PIL, возвращают рамки xywh в исходных пикселях."""
    if key == "yolo":
        import ultralytics
        weights = CHECKPOINTS["transfer"]
        model = ultralytics.YOLO(str(weights), task="detect")
        check(model.names == dict(enumerate(NAMES)), model.names)
        meta = dict(version=ultralytics.__version__, classes=NAMES, imgsz=640,
                    end2end=bool(model.model.end2end), parameters=sum(p.numel() for p in model.model.parameters()))

        def predict(rgb, im):
            # У этих весов end2end=False. Оставляем штатную обработку Ultralytics с IoU 0.50.
            result, = model.predict(source=rgb, imgsz=640, conf=0.0, max_det=300, device=0,
                                    verbose=False, save=False, iou=.5)
            check(result.orig_shape == (im["height"], im["width"]), im)
            counts, boxes = Counter(), []
            for x, y, x2, y2, score, cls in sorted(result.boxes.data.tolist(), key=lambda b: -b[4]):
                if x2 > x and y2 > y and counts[cls] < MAX_DET:
                    counts[cls] += 1
                    boxes.append(dict(image_id=im["id"], category_id=int(cls)+1, score=score,
                                      bbox=[x, y, x2-x, y2-y]))
            return boxes
    else:
        import transformers
        from train.grounding_dino_training import Config, load_base
        run = DINOS[key]
        exp, status = read(run / "experiment.json"), read(run / "status.json")
        cfg = Config(**exp["settings"])
        check(not cfg.smoke and status["phase"] == "completed", run)
        check(exp["caption"] == cfg.caption and read(run / "best/classes.json") ==
              dict(zip(cfg.class_names, cfg.phrases, strict=True)), "Inconsistent DINO prompts")
        weights = run / "best/model.safetensors"
        model, processor, groups = load_base(cfg, run / "best")
        model.eval()
        meta = dict(version=transformers.__version__, classes=cfg.class_names, caption=cfg.caption,
                    best_epoch=status["best_epoch"], resize=[cfg.short, cfg.long],
                    parameters=sum(p.numel() for p in model.parameters()))

        def predict(rgb, im):
            inputs = processor(images=[rgb], text=[cfg.caption], return_tensors="pt").to("cuda")
            result = model(**inputs)
            return list(detections(result, groups, im))

    meta.update(weights=weights.relative_to(ROOT.parent).as_posix(), sha256=sha(weights))
    return predict, meta


def infer(key, split, images, predict):
    """Одинаковый таймер для всех моделей. Загрузка файла вынесена за границы замера."""
    import torch
    root = (MERGED if split == "test" else DATA) / "images" / split
    output = CACHE / f"{split}_{key}.jsonl"
    tmp = output.with_suffix(".tmp")
    elapsed = []
    with torch.inference_mode(), tmp.open("w", encoding="utf-8") as f:
        for i, im in enumerate(images):
            with Image.open(root / im["file_name"]) as src:
                rgb = src.convert("RGB")
            check(rgb.size == (im["width"], im["height"]), im)
            if i == 0:
                for _ in range(5):
                    predict(rgb, im)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            boxes = predict(rgb, im)
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter()-start)*1000)
            print(json.dumps(dict(image_id=im["id"], detections=boxes)), file=f)
            if (i+1) % 200 == 0:
                print(key, split, i+1, "/", len(images), flush=True)
    tmp.replace(output)
    return dict(count=len(images), mean_ms=float(np.mean(elapsed)), median_ms=float(np.median(elapsed)),
                p95_ms=float(np.percentile(elapsed, 95)), fps=1000/float(np.mean(elapsed)),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20, predictions_sha256=sha(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fresh-val", action="store_true",
                        help="Recompute DINO val at batch 1 instead of using saved best epoch (batch 2)")
    group.add_argument("--test-only", action="store_true",
                       help="Repeat the external test, preserving verified validation predictions")
    args = parser.parse_args()
    import torch
    check(torch.cuda.is_available(), "CUDA required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    gt = test_data()
    save(TEST, gt)
    for key in args.models:
        print("Loading", key, flush=True)
        predict, meta = setup(key)
        meta.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, batch=1,
                    test_sha256=sha(TEST), val_sha256=sha(VAL))
        if args.test_only:
            previous = read(OUT / f"{key}.json")
            check(previous["sha256"] == meta["sha256"] and previous["val_sha256"] == meta["val_sha256"],
                  "Validation weights or dataset changed")
            meta["val"] = previous["val"]
        meta["test"] = infer(key, "test", gt["images"], predict)
        print(key, meta["test"], flush=True)
        if not args.test_only and (key == "yolo" or args.fresh_val):
            meta["val"] = infer(key, "val", read(VAL)["images"], predict)
        elif not args.test_only:
            run = DINOS[key]
            status = read(run / "status.json")
            check(status["best_epoch"] == status["epochs"], "Use --fresh-val for a non-final best epoch")
            meta["val"] = dict(saved_best=True, predictions_sha256=sha(run / "val_predictions.jsonl"))
        save(OUT / f"{key}.json", meta)
        del predict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
