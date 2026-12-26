"""Выбор одного порога на модель только по VehiDE. Внешний тест используется после выбора."""
import csv
from collections import defaultdict

import numpy as np

from damage_metrics import (MODELS, NAMES, OUT, TEST, TWO, VAL, check, predictions,
                            read, resample, write_csv)

GRID = np.arange(1, 100) / 100


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x+w, u+s)-max(x, u)) * max(0, min(y+h, v+t)-max(y, v))
    return area/(w*h+s*t-area)


def matches(gt, ds):
    """Независимая проверка TP, FP и FN без pycocotools для IoU 0,50.

    Предсказания обрабатываются по убыванию уверенности, каждая эталонная
    рамка доступна до первого совпадения. Остаток списка не меняет уже
    засчитанные совпадения при более высоких порогах.
    """
    image_ix = {im["id"]: i for i, im in enumerate(gt["images"])}
    truth = defaultdict(list)
    counts = np.zeros((len(image_ix), len(TWO)), dtype=int)
    for obj in gt["annotations"]:
        name = NAMES[obj["category_id"]-1]
        if name in TWO:
            check(not obj["iscrowd"], "Unexpected crowd box")
            ix = image_ix[obj["image_id"]], TWO.index(name)
            truth[ix].append(obj["bbox"])
            counts[ix] += 1
    events = []
    for d in sorted((d for d in ds if d["score"] >= GRID[0]), key=lambda d: -d["score"]):
        ix = image_ix[d["image_id"]], TWO.index(NAMES[d["category_id"]-1])
        choices = truth[ix]
        overlap, pos = max(((iou(d["bbox"], b), k) for k, b in enumerate(choices)), default=(0, -1))
        if overlap >= .5:
            choices.pop(pos)
        events.append((*ix, d["score"], int(overlap >= .5)))
    return counts, np.asarray(events, dtype=float).reshape(-1, 4)


def evaluate(data, threshold):
    gt, events = data
    selected = events[events[:, 2] >= threshold]
    i, j, _, ok = selected.T.astype(int)
    hits = np.zeros(gt.shape + (3,), dtype=int)
    np.add.at(hits, (i, j, 1-ok), 1)
    hits[:, :, 2] = gt - hits[:, :, 0]
    tp, fp, fn = hits.sum(axis=0).T
    row = dict(threshold=float(threshold), TP=int(tp.sum()), FP=int(fp.sum()), FN=int(fn.sum()),
               precision=float((tp/np.maximum(tp+fp, 1)).mean()), recall=float((tp/(tp+fn)).mean()),
               F1=float((2*tp/(2*tp+fp+fn)).mean()))
    return row, {c: hits[:, k] for k, c in enumerate(TWO)}


def main():
    with (OUT/"metrics.csv").open(encoding="utf-8-sig") as f:
        ref = {(r["model"], r["group"], r["label"]): r for r in csv.DictReader(f)}
    chosen, curves, test_rows, paired = {}, [], [], {}
    for split, source in (("val", VAL), ("test", TEST)):
        gt = read(source)
        for key in MODELS:
            meta = read(OUT/f"{key}.json")
            ds = predictions(key, split, gt, meta, TWO)
            data = matches(gt, ds)
            base, by_class = evaluate(data, .25)
            for c, values in by_class.items():
                row = ref[key, "val3" if split == "val" else "test2", c]
                check(list(values.sum(axis=0)) == [int(row[k]) for k in ("TP", "FP", "FN")], (key, c))
            if split == "val":
                sweep = [evaluate(data, t)[0] for t in GRID]
                # При равном F1 берём больший порог для уменьшения числа ложных тревог.
                chosen[key] = max(sweep, key=lambda r: (r["F1"], r["threshold"]))
                curves.extend(dict(model=key, **row) for row in sweep)
            else:
                locked, paired[key] = evaluate(data, chosen[key]["threshold"])
                test_rows.extend([dict(model=key, mode="fixed", **base),
                                  dict(model=key, mode="val_selected", **locked)])
                print(key, "val", chosen[key], "test", locked)
            del ds
    ci = resample(paired["yolo"], paired["dino3"], TWO)
    print("Paired macro F1 interval", ci)
    write_csv("thresholds_val.csv", curves)
    write_csv("thresholds_test.csv", test_rows)
    from damage_predict import save
    save(OUT/"selected.json", dict(validation=chosen, test_CI_yolo_minus_dino3=ci))


if __name__ == "__main__":
    main()
