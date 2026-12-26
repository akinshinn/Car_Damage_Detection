"""Сравнение детекции по COCO. Использует файлы damage_predict.py, без запуска GPU."""
import csv
import json
import math
from collections import Counter

import numpy as np

from damage_predict import CACHE, DINOS, MODELS, NAMES, OUT, TEST, VAL, check, read, save, sha, test_data
from grounding_dino_vehide import MAX_DET, THRESHOLD
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

THREE = ["mop_lom", "tray_son", "rach"]
TWO = THREE[:2]
GROUPS = {"val3": THREE, "val7": NAMES, "test2": TWO, "cardd2": TWO, "cpd2": TWO}
FIELDS = ["precision", "recall", "F1", "AP50", "AP50_90", "AP50_95"]
DISPLAY = {"yolo": "YOLOv10s", "dino3": "DINO 3 · подробные", "dino7": "DINO 7 · короткие"}
RU = dict(zip(NAMES, ["Отсутствующая деталь", "Разрыв материала", "Вмятина",
                      "Царапина", "Разбитое стекло", "Пробоина", "Сломанная фара или деталь"]))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_gt(full, small):
    """Проверить на уровне каждой рамки, что val DINO3 является проекцией val DINO7."""
    check(full["images"] == small["images"], "Image dimensions/order differ")
    for doc, names in [(full, NAMES), (small, THREE)]:
        check(doc["categories"] == [dict(id=i+1, name=c) for i, c in enumerate(names)], names)
    def records(doc, classes):
        return [(r["image_id"], classes[r["category_id"]-1], r["bbox"]) for r in doc["annotations"]
                if classes[r["category_id"]-1] in THREE]
    check(records(full, NAMES) == records(small, THREE), "Different val target boxes")


def predictions(model, split, gt, meta, classes):
    """Переносим локальные ID через имена. Общий порядок COCO начинается с единицы."""
    obj = meta[split]
    path = DINOS[model] / "val_predictions.jsonl" if obj.get("saved_best") else CACHE / f"{split}_{model}.jsonl"
    check(sha(path) == obj["predictions_sha256"], path)
    local = {i+1: NAMES.index(label)+1 for i, label in enumerate(meta["classes"])}
    needed = {NAMES.index(label)+1 for label in classes}
    check(needed <= set(local.values()), model)
    result = []
    with path.open(encoding="utf-8") as stream:
        for line, image in zip(stream, gt["images"], strict=True):
            row = json.loads(line)
            check(row["image_id"] == image["id"], path)
            seen = Counter()
            for det in row["detections"]:
                cat = local[det["category_id"]]
                seen[cat] += 1
                check(det["image_id"] == image["id"] and seen[cat] <= MAX_DET, row["image_id"])
                x, y, w, h = det["bbox"]
                check(0 <= det["score"] <= 1 and w > 0 and h > 0 and min(x, y) >= -.001
                      and x+w <= image["width"]+.001 and y+h <= image["height"]+.001, det)
                if cat in needed:
                    result.append(dict(det, category_id=cat))
    return result


def measure(gt, predictions, classes, prefix="", on_evaluated=None):
    """COCO сопоставляет рамки по убыванию уверенности отдельно по кадру и классу."""
    truth = COCO()
    images = [im for im in gt["images"] if im["file_name"].startswith(prefix)]
    img_index = {im["id"]: i for i, im in enumerate(images)}
    cats = [c for c in gt["categories"] if c["name"] in classes]
    cat_map = {c["id"]: c["name"] for c in cats}
    annotations = [a.copy() for a in gt["annotations"]
                   if a["category_id"] in cat_map and a["image_id"] in img_index]
    check(len(images) == len(img_index) > 0 and set(cat_map.values()) == set(classes), prefix)
    truth.dataset = dict(images=images, categories=cats, annotations=annotations)
    truth.createIndex()
    dt = [d.copy() for d in predictions if d["image_id"] in img_index]
    detector = truth.loadRes(dt) if dt else COCO()
    ev = COCOeval(truth, detector, "bbox")
    ev.params.iouThrs = np.linspace(.50, .95, 10)
    ev.params.maxDets = [MAX_DET]
    ev.params.areaRng = [ev.params.areaRng[0]]
    ev.params.areaRngLbl = ["all"]
    ev.evaluate()
    ev.accumulate()
    if on_evaluated is not None:
        on_evaluated(ev, cat_map, img_index)
    # Одно изображение может содержать разные классы. Сохраняем статистику для парного бутстрэпа.
    hits = {c: np.zeros((len(images), 3), dtype=np.int32) for c in classes}
    for item in ev.evalImgs:
        if item is None:
            continue
        keep = (np.asarray(item["dtScores"]) >= THRESHOLD) & ~item["dtIgnore"][0]
        found = (item["dtMatches"][0] > 0) & keep
        n_gt = np.count_nonzero(item["gtIgnore"] == 0)
        hits[cat_map[item["category_id"]]][img_index[item["image_id"]]] = (
            found.sum(), keep.sum()-found.sum(), n_gt-found.sum())
    rows = {}
    for k, cat in enumerate(ev.params.catIds):
        name = cat_map[cat]
        tp, fp, fn = map(int, hits[name].sum(axis=0))
        ap = ev.eval["precision"][:, :, k, 0, 0]
        check(tp+fn > 0 and ap.min() >= 0, f"No ground truth for {name}")
        rows[name] = dict(GT=tp+fn, TP=tp, FP=fp, FN=fn, precision=tp/max(1, tp+fp),
                          recall=tp/(tp+fn), F1=2*tp/(2*tp+fp+fn), AP50=float(ap[0].mean()),
                          AP50_90=float(ap[:9].mean()), AP50_95=float(ap.mean()))
    return rows, hits, images


def aggregate(rows, classes):
    return {k: sum(rows[c][k] for c in classes) for k in ("GT", "TP", "FP", "FN")} | {
        k: float(np.mean([rows[c][k] for c in classes])) for k in FIELDS}


def resample(a, b, classes, repeats=2000):
    """95% интервал разницы макро-F1 при фиксированном пороге. Одни индексы для обеих моделей."""
    def stack(h):
        return np.stack([h[c] for c in classes], axis=1)
    first, second = stack(a), stack(b)
    rng = np.random.default_rng(42)
    def f1(x, ix):
        summed = x[ix].sum(axis=1)
        tp, fp, fn = np.moveaxis(summed, -1, 0)
        return (2*tp / np.maximum(1, 2*tp+fp+fn)).mean(axis=1)
    diff = []
    for start in range(0, repeats, 50):
        ix = rng.integers(0, len(first), (min(50, repeats-start), len(first)))
        diff.extend(f1(first, ix)-f1(second, ix))
    return np.percentile(diff, [2.5, 97.5]).tolist()


def cross_check(model, rows):
    """Повторный подсчёт должен воспроизвести сохранённую валидацию лучшей эпохи."""
    with (DINOS[model] / "val_per_class.csv").open(encoding="utf-8-sig") as f:
        for item in csv.DictReader(f):
            result = rows[item["label"]] if item["label"] != "macro" else aggregate(rows, list(rows))
            for k, v in result.items():
                if k in item:
                    check(math.isclose(v, float(item[k]), abs_tol=1e-7), (model, item, k, v))


def report(rows, metas, intervals):
    titles = {"val3": "VehiDE · три общих класса", "test2": "Внешний тест · два общих класса",
              "cardd2": "Внешний тест · только CarDD", "cpd2": "Внешний тест · только CPD и car dent",
              "val7": "Дополнительно · семь классов VehiDE"}
    def pct(x):
        return f"{x*100:.2f}".replace(".", ",")
    lines = ["# YOLOv10s и Grounding DINO Base", "",
             "Все метрики качества даны в процентах. У каждого класса одинаковый вес. "
             "Precision, Recall и F1 рассчитаны при уверенности ≥ 0,25 и IoU ≥ 0,50. "
             "Метрики AP используют все сохранённые оценки уверенности.", ""]
    for key, title in titles.items():
        group = [r for r in rows if r["group"] == key]
        lines.extend([f"## {title}", "", f"Кадров {group[0]['images']}. "
                      f"Целевых объектов {sum(r['GT'] for r in group if r['model']=='yolo' and r['label']!='macro')}.",
                      "", "| Модель | Precision | Recall | F1 | mAP50 | mAP50–90 | mAP50–95 | TP | FP | FN |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in group:
            if r["label"] == "macro":
                vals = [pct(r[k]) for k in FIELDS] + [str(r[k]) for k in ("TP","FP","FN")]
                lines.append("| " + " | ".join([DISPLAY[r["model"]]]+vals) + " |")
        lines += ["", "| Класс | Модель | Объекты | Precision | Recall | F1 | AP50 | AP50–90 | AP50–95 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for label in GROUPS[key]:
            for r in group:
                if r["label"] == label:
                    cells = [RU[label], DISPLAY[r["model"]], str(r["GT"])] + [pct(r[k]) for k in FIELDS]
                    lines.append("| " + " | ".join(cells) + " |")
        if key in intervals:
            lo, hi = intervals[key]
            lines += ["", f"Парный бутстрэп по изображениям, 2 000 повторов, seed 42. "
                      f"95%-й интервал разности макро-F1 (YOLOv10s минус DINO 3) от {pct(lo)} до {pct(hi)} п. п."]
        lines.append("")
    lines += ["## Скорость на 466 тестовых снимках", "",
              f"{metas['yolo']['gpu']}, batch 1. Замер включает подготовку уже прочитанного RGB-кадра, "
              "вызов модели и получение готовых рамок на CPU. Пять прогревочных вызовов исключены.", "",
              "| Модель | Параметры, млн | Среднее, мс | Медиана, мс | p95, мс | Кадров/с | Пик PyTorch, МиБ |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, meta in metas.items():
        stats = meta["test"]
        vals = [meta["parameters"]/1e6] + [stats[k] for k in ("mean_ms","median_ms","p95_ms","fps","peak_allocated_MiB")]
        lines.append("| " + DISPLAY[key] + " | " + " | ".join(f"{x:.2f}".replace(".", ",") for x in vals) + " |")
    lines += ["", "Методика, ограничения и команды запуска приведены в [README.md](README.md)."]
    (OUT / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    val, test = read(VAL), read(TEST)
    validate_gt(val, read(DINOS["dino3"] / "val_ground_truth.json"))
    check(test == test_data(), "Merged test changed")
    metas = {m: read(OUT / f"{m}.json") for m in MODELS}
    stats, samples = [], {}
    for model, meta in metas.items():
        check(meta["val_sha256"] == sha(VAL) and meta["test_sha256"] == sha(TEST), model)
        check(meta["classes"] == (THREE if model == "dino3" else NAMES), model)
        for split, gt in (("test", test), ("val", val)):
            classes = TWO if split == "test" else meta["classes"]
            preds = predictions(model, split, gt, meta, classes)
            for prefix in (["", "cardd_", "cpd_"] if split == "test" else [""]):
                results, hits, images = measure(gt, preds, classes, prefix)
                if split == "val" and meta[split].get("saved_best"):
                    cross_check(model, results)
                if split == "test":
                    keys = [prefix.rstrip("_")+"2" if prefix else "test2"]
                else:
                    keys = ["val3"] + (["val7"] if model != "dino3" else [])
                for key in keys:
                    group = GROUPS[key]
                    avg = aggregate(results, group)
                    for label in group+["macro"]:
                        metrics = avg if label == "macro" else results[label]
                        stats.append(dict(group=key, model=model, label=label, images=len(images), **metrics))
                    samples[key, model] = hits
                    print(model, key, avg, flush=True)
            del preds
    for model in MODELS:
        for field in ("GT", "TP", "FP", "FN", "images"):
            values = {r["group"]: r[field] for r in stats if r["label"]=="macro" and r["model"]==model}
            check(values["test2"] == values["cardd2"]+values["cpd2"], (model, field))
    ci = {key: resample(samples[key,"yolo"], samples[key,"dino3"], GROUPS[key]) for key in ("val3","test2")}
    write_csv("metrics.csv", stats)
    save(OUT / "f1_intervals.json", ci)
    report(stats, metas, ci)


if __name__ == "__main__":
    main()
