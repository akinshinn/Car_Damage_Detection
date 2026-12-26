"""Paired image bootstrap of COCO AP, fixed-threshold metrics and image ROC-AUC."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from train.validation_bootstrap import weighted_auc

FIELDS = ["AP50_95", "AP50", "F1", "precision", "recall", "AP50_90", "ROC_AUC"]
CLASS_FIELDS = ["AP50_95", "F1", "ROC_AUC"]


def capture(ranks, key, ev, cat_map, img_index):
    """Keep COCO's stable score order and per-image TP assignments, all IoUs."""
    for cid, name in cat_map.items():
        items = [x for x in ev.evalImgs if x is not None and x["category_id"] == cid]
        if any(x["dtIgnore"].any() or np.any(x["gtIgnore"]) for x in items):
            raise ValueError("Expected all-area evaluation without ignored objects")
        order = np.argsort(-np.concatenate([x["dtScores"] for x in items]), kind="stable")
        ids = np.repeat([img_index[x["image_id"]] for x in items],
                        [len(x["dtScores"]) for x in items])[order].astype(np.int32)
        matched = np.concatenate([x["dtMatches"] for x in items], axis=1)[:, order] > 0
        tp = [np.flatnonzero(row) for row in matched]
        # No precision maximum can be improved by a trailing false positive.
        stop = max((int(t[-1])+1 for t in tp if len(t)), default=0)
        ranks[key, name] = ids[:stop].copy(), tp


def evaluate(weights, hits, rank):
    """Exact interpolated COCO precision at 101 recalls with image multiplicity weights."""
    ids, matches, confidence = rank
    tp, fp, fn = (weights @ hits).T
    total = tp + fn
    if np.any(total == 0):
        raise ValueError("Bootstrap replicate missing a target class")
    ap = np.zeros((len(weights), 10))
    grid = np.linspace(0, 1, 101)
    # Chunked cumulative ranks bound memory even for hundreds of thousands of boxes.
    step = max(1, min(64, 1_000_000 // max(1, len(ids))))
    for start in range(0, len(weights), step):
        sl = slice(start, start+step)
        w = weights[sl]
        ranks = np.take(w, ids, axis=1, mode="clip")
        np.cumsum(ranks, axis=1, out=ranks)
        offset = 2 * np.arange(len(w))[:, None]
        for j, t in enumerate(matches):
            if not len(t):
                continue
            num = np.take(w, ids[t], axis=1, mode="clip")
            np.cumsum(num, axis=1, out=num)
            den = ranks[:, t]
            prec = num / np.maximum(1, den)
            envelope = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
            # Locate first rank at each recall. The offset separates rows for searchsorted.
            # Use integer recall counts to avoid changing equality at grid boundaries.
            target = grid * total[sl, None]
            k = np.floor(target).astype(np.int32)
            k += (k / total[sl, None] < grid)
            stride = int(total[sl].max()) + 1
            shift = offset * stride
            pos = np.searchsorted((num + shift).ravel(), k + shift)
            pos -= np.arange(len(w))[:, None] * len(t)
            val = np.take_along_axis(envelope, np.minimum(pos, len(t)-1), axis=1)
            ap[sl, j] = np.where(pos < len(t), val, 0).mean(axis=1)
    return np.column_stack([ap.mean(axis=1), ap[:, 0], 2*tp/(2*tp+fp+fn),
                            tp/np.maximum(1, tp+fp), tp/total, ap[:, :9].mean(axis=1),
                            weighted_auc(weights, hits[:, 0] + hits[:, 2] > 0, confidence)])


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(p)[order] * np.arange(len(p), 0, -1)))
    return adjusted


def compare(scores, ranks, groups, repeats=4999, seed=42, *,
            class_pairs=(("merged", "previous"),), class_fields=CLASS_FIELDS):
    """First row is the original sample. Reuse identical draws for every contrast."""
    n = len(next(iter(scores["merged"][1].values())))
    weights = np.ones((repeats+1, n), dtype=np.int32)
    rng = np.random.default_rng(seed)
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(0, n, n), minlength=n)

    def run(pair):
        model, c = pair
        raw, hits, _ = scores[model]
        values = evaluate(weights, hits[c], ranks[pair])
        np.testing.assert_allclose(values[0], [raw[c][f] for f in FIELDS], atol=1e-10, rtol=0)
        return pair, values

    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = dict(pool.map(run, ranks))

    def contrast(a, b, classes, label, fields):
        delta = np.mean([samples[a,c] - samples[b,c] for c in classes], axis=0)
        for field in fields:
            d = delta[:, FIELDS.index(field)]
            replicates = d[1:][np.isfinite(d[1:])]
            if not np.isfinite(d[0]) or not len(replicates):
                continue
            low, high = np.quantile(replicates, [.025, .975])
            # Approximate null by centering the paired bootstrap differences.
            count = np.count_nonzero(np.abs(replicates - d[0]) >= abs(d[0]) - 1e-14)
            yield dict(group=label, model=a, reference=b, metric=field, delta=d[0],
                       low=low, high=high, p=(1+count)/(len(replicates)+1),
                       repeats=len(replicates), seed=seed)

    def adjust(rows):
        frame = pd.DataFrame(rows)
        frame["p_holm"] = holm(frame.p.to_numpy())
        frame["significant"] = frame.p_holm < .05
        return frame

    overall = adjust(row for classes in groups
                     for a,b in combinations([m for m in scores if set(classes) <= scores[m][0].keys()], 2)
                     for row in contrast(a, b, classes, len(classes), FIELDS))
    detail = adjust(row for a, b in class_pairs for c in groups[0]
                    for row in contrast(a, b, [c], c, class_fields))
    return overall, detail
