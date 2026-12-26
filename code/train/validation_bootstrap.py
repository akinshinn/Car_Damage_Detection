"""Image-level bootstrap confidence intervals for saved VehiDE detection models.

Matching is computed once per image by Ultralytics. Bootstrap repetitions resample
whole images (including every prediction and target), then recompute dataset AP.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


METRICS = ("precision", "recall", "mAP50", "mAP50-95")
F1_DEFINITION = "2 * mean_precision * mean_recall / (mean_precision + mean_recall)"


def f1_score(precision, recall):
    """Harmonic mean of the reported class-averaged P/R, zero when both are zero."""
    precision, recall = np.broadcast_arrays(np.asarray(precision, dtype=float),
                                           np.asarray(recall, dtype=float))
    return np.divide(2 * precision * recall, precision + recall,
                     out=np.zeros_like(precision), where=(precision + recall) > 0)


def weighted_auc(weights, present, confidence):
    """Weighted positive-negative concordance with half credit for tied scores."""
    order = np.argsort(confidence, kind="stable")
    scores = confidence[order]
    groups = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    positive = present[order]
    result = np.full(len(weights), np.nan)
    for start in range(0, len(weights), 64):
        sl = slice(start, start + 64)
        w = weights[sl, :][:, order]
        positives = np.add.reduceat(w * positive, groups, axis=1)
        negatives = np.add.reduceat(w * ~positive, groups, axis=1)
        pairs = positives.sum(axis=1) * negatives.sum(axis=1)
        concordant = (positives * (negatives.cumsum(axis=1) - 0.5 * negatives)).sum(axis=1)
        np.divide(concordant, pairs, out=result[sl], where=pairs > 0)
    return result


def image_resample_weights(n_images, n_bootstrap, seed):
    """Include the original sample, then bootstrap draws in canonical image order."""
    weights = np.ones((n_bootstrap + 1, n_images), dtype=np.int32)
    rng = np.random.default_rng(seed)
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(0, n_images, size=n_images), minlength=n_images)
    return weights


def roc_auc_by_class(stats, class_ids, weights=None):
    """Image-presence ROC-AUC from each class's maximum saved confidence per image."""
    n = len(stats.image_names)
    if weights is None:
        weights = np.ones((1, n), dtype=np.int32)
    else:
        canonical_rank = np.argsort(np.argsort(stats.image_names, kind="stable"))
        weights = weights[:, canonical_rank]
    values = {}
    for class_id in class_ids:
        present = np.zeros(n, dtype=bool)
        present[stats.target_image[stats.target_cls == class_id]] = True
        confidence = np.zeros(n)
        mask = stats.pred_cls == class_id
        np.maximum.at(confidence, stats.pred_image[mask], stats.conf[mask])
        values[class_id] = weighted_auc(weights, present, confidence)
    return values


def format_ci_annotation(estimate, lower, upper):
    """Show CI endpoint values explicitly labeled upper and lower."""
    return rf"${estimate:.3f}^{{\mathrm{{upper}}\ {upper:.3f}}}_{{\mathrm{{lower}}\ {lower:.3f}}}$"


def add_f1_intervals(run_root, table):
    """Derive F1 and its percentile CI from paired P/R in existing bootstrap caches.

    This reports H(mean P, mean R); class-wise F1 cannot be recovered from these
    caches. Source tables, predictions, weights, and four-column caches are kept.
    """
    base = table[table["metric"] != "F1"].copy()
    rows = []
    cache = Path(run_root) / "bootstrap" / "cache"
    for (model, checkpoint, epoch), group in base.groupby(
            ["model", "checkpoint", "epoch"], dropna=False, sort=False):
        if len(group) != len(METRICS) or set(group["metric"]) != set(METRICS):
            raise ValueError(f"Неполные исходные метрики для F1: {model}, {checkpoint}, {epoch}")
        ordered = group.set_index("metric").loc[list(METRICS)]
        template = group[group["metric"] == "precision"].iloc[0].to_dict()
        tag = "best" if checkpoint == "best" else f"epoch{int(epoch):02d}"
        sample_path = cache / f"{model}_{tag}_bootstrap.npz"
        metadata = json.loads(sample_path.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1:
            raise ValueError(f"Неизвестная версия bootstrap-кэша: {sample_path.name}")
        for key in ("confidence", "n_bootstrap", "seed"):
            if not (group[key] == metadata[key]).all():
                raise ValueError(f"Настройки F1-кэша не совпадают: {sample_path.name}, {key}")
        with np.load(sample_path, allow_pickle=False) as saved:
            point, samples = saved["point"], saved["samples"]
        if (point.shape != (len(METRICS),)
                or samples.shape != (metadata["n_bootstrap"], len(METRICS))
                or not np.isfinite(point).all() or not np.isfinite(samples).all()
                or (samples < 0).any() or (samples > 1).any()):
            raise ValueError(f"Повреждён bootstrap-кэш: {sample_path.name}")
        alpha = (1 - float(metadata["confidence"])) / 2
        lower, upper = np.quantile(samples, [alpha, 1 - alpha], axis=0)
        if not (np.allclose(point, ordered["estimate"], atol=1e-12, rtol=0)
                and np.allclose(lower, ordered["ci_lower"], atol=1e-12, rtol=0)
                and np.allclose(upper, ordered["ci_upper"], atol=1e-12, rtol=0)):
            raise ValueError(f"Bootstrap-кэш отличается от таблицы ДИ: {sample_path.name}")
        f1_samples = f1_score(samples[:, 0], samples[:, 1])
        f1_lower, f1_upper = np.quantile(f1_samples, [alpha, 1 - alpha])
        rows.append({**template, "metric": "F1", "estimate": float(f1_score(point[0], point[1])),
                     "ci_lower": float(f1_lower), "ci_upper": float(f1_upper)})
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True)


def add_roc_auc_intervals(run_root, table, *, class_ids, stats_cache=None):
    """Add macro ROC-AUC using the same validation cohort and bootstrap draws."""
    bootstrap = Path(run_root) / "bootstrap"
    cache = bootstrap / "cache"
    stats_cache = cache if stats_cache is None else Path(stats_cache)
    config = json.loads((bootstrap / "ci_config.json").read_bytes())
    images = tuple(sorted(json.loads((bootstrap / "validation_images.json").read_bytes())["images"]))
    excluded = config.get("excluded_images", [])
    weights = image_resample_weights(len(images), config["n_bootstrap"], config["seed"])
    alpha = (1 - config["confidence"]) / 2
    class_ids = tuple(class_ids)
    rows = []
    base = table[table["metric"] != "ROC-AUC"]
    for row in base[base["metric"] == "precision"].to_dict("records"):
        tag = "best" if row["checkpoint"] == "best" else f"epoch{int(row['epoch']):02d}"
        prefix = f"{row['model']}_{tag}"
        stats_path = stats_cache / f"{prefix}_image_stats.npz"
        sample_meta = json.loads((cache / f"{prefix}_bootstrap.json").read_bytes())
        stats_meta = json.loads(stats_path.with_suffix(".json").read_bytes())
        if (sample_meta["stats_sha256"] != _sha256(stats_path)
                or stats_meta["data_signature"] != config["data_signature"]
                or sample_meta.get("excluded_images", []) != excluded
                or any(sample_meta[key] != row[key] or row[key] != config[key]
                       for key in ("n_bootstrap", "confidence", "seed"))):
            raise ValueError(f"ROC-AUC bootstrap metadata does not match: {prefix}")
        stats = ImageStats.load(stats_path).exclude_images(excluded)
        if tuple(sorted(stats.image_names.tolist())) != images or row["n_images"] != len(images):
            raise ValueError(f"ROC-AUC validation images do not match: {prefix}")
        macro = np.mean(list(roc_auc_by_class(stats, class_ids, weights).values()), axis=0)
        samples = macro[1:]
        valid = samples[np.isfinite(samples)]
        lo, hi = np.quantile(valid, [alpha, 1 - alpha]) if len(valid) else (np.nan, np.nan)
        rows.append({**row, "metric": "ROC-AUC", "estimate": macro[0],
                     "ci_lower": lo, "ci_upper": hi, "n_bootstrap": len(valid)})
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True)


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class ImageStats:
    image_names: np.ndarray
    tp: np.ndarray
    conf: np.ndarray
    pred_cls: np.ndarray
    target_cls: np.ndarray
    pred_image: np.ndarray
    target_image: np.ndarray

    @classmethod
    def from_validator(cls, validator):
        values = validator.metrics.stats
        image_names = np.asarray(list(validator.metrics.box.image_metrics), dtype=str)
        n = len(image_names)
        assert n == len(values["tp"]) == len(values["target_cls"])
        return cls(
            image_names=image_names,
            tp=np.concatenate(values["tp"]).copy(),
            conf=np.concatenate(values["conf"]).copy(),
            pred_cls=np.concatenate(values["pred_cls"]).copy(),
            target_cls=np.concatenate(values["target_cls"]).copy(),
            pred_image=np.repeat(np.arange(n), [len(x) for x in values["conf"]]),
            target_image=np.repeat(np.arange(n), [len(x) for x in values["target_cls"]]),
        )

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as values:
            return cls(**{key: values[key] for key in cls.__dataclass_fields__})

    def exclude_images(self, excluded):
        """Filter whole images and remap their prediction and annotation indices."""
        keep = ~np.isin(self.image_names, tuple(excluded))
        if keep.all():
            return self
        new_index = keep.cumsum() - 1
        pred = keep[self.pred_image]
        target = keep[self.target_image]
        return ImageStats(self.image_names[keep], self.tp[pred], self.conf[pred],
                          self.pred_cls[pred], self.target_cls[target],
                          new_index[self.pred_image[pred]], new_index[self.target_image[target]])

    def evaluate(self, image_counts: np.ndarray | None = None) -> np.ndarray:
        """Recompute AP on the resampled multiset; counts repeat complete images."""
        from ultralytics.utils.metrics import ap_per_class

        if image_counts is None:
            tp, conf, pred_cls, target_cls = self.tp, self.conf, self.pred_cls, self.target_cls
        else:
            counts = np.asarray(image_counts)
            if counts.shape != (len(self.image_names),) or (counts < 0).any() or not np.equal(counts, counts.astype(int)).all():
                raise ValueError("image_counts must contain a nonnegative integer count per image")
            pred_ids = np.repeat(np.arange(len(self.conf)), counts[self.pred_image].astype(int))
            target_ids = np.repeat(np.arange(len(self.target_cls)), counts[self.target_image].astype(int))
            tp, conf, pred_cls = self.tp[pred_ids], self.conf[pred_ids], self.pred_cls[pred_ids]
            target_cls = self.target_cls[target_ids]
        if not len(target_cls):
            raise ValueError("A bootstrap sample has no annotated objects")
        result = ap_per_class(tp, conf, pred_cls, target_cls, plot=False)
        precision, recall, ap = result[2], result[3], result[5]
        return np.asarray([precision.mean(), recall.mean(), ap[:, 0].mean(), ap.mean()])


class ValidationCollector:
    """Reuse one RAM-cached validation loader; persist per-image prediction stats."""

    def __init__(self, data_yaml, output_dir, *, imgsz=640, batch=16, device=0, workers=0):
        self.data_yaml = Path(data_yaml).resolve()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loader = None
        self.args = dict(data=str(self.data_yaml), split="val", mode="val", task="detect",
                         imgsz=imgsz, batch=batch, device=device, workers=workers,
                         plots=False, save_json=False, save_txt=False, verbose=False,
                         cache="ram", rect=True, conf=0.001, iou=0.7, max_det=300,
                         nms=True, quantize=None, fraction=1.0, augment=False)
        self.data_signature = self._data_signature()

    def _data_signature(self):
        import yaml

        cfg = yaml.safe_load(self.data_yaml.read_text(encoding="utf-8"))
        root = Path(cfg["path"]).resolve()
        manifest = root / cfg["val"]
        digest = hashlib.sha256(self.data_yaml.read_bytes() + manifest.read_bytes())
        for name in manifest.read_text(encoding="utf-8").splitlines():
            image = Path(name)
            label = root / "labels" / "val" / (image.stem + ".txt")
            stat = image.stat()
            digest.update(f"{image.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
            digest.update(label.read_bytes())
        return digest.hexdigest()

    def collect(self, weights, tag):
        import torch
        from ultralytics.models.yolo.detect.val import DetectionValidator

        weights = Path(weights).resolve()
        cache_path = self.output_dir / f"{tag}_image_stats.npz"
        metadata_path = cache_path.with_suffix(".json")
        expected = {"schema_version": 1, "checkpoint_sha256": _sha256(weights), "data_signature": self.data_signature,
                    "ultralytics": importlib.metadata.version("ultralytics"), "args": self.args}
        if cache_path.is_file() and metadata_path.is_file():
            if json.loads(metadata_path.read_text(encoding="utf-8")) == expected:
                return ImageStats.load(cache_path)

        class CaptureValidator(DetectionValidator):
            def get_stats(self):
                self.image_stats = ImageStats.from_validator(self)
                result = super().get_stats()
                # This guards the extraction against changes in the Ultralytics API.
                np.testing.assert_allclose(self.image_stats.evaluate(), self.metrics.box.mean_results(), atol=1e-12)
                return result

        validator = CaptureValidator(dataloader=self.loader,
            save_dir=self.output_dir / "inference", args={**self.args, "model": str(weights)})
        started = time.perf_counter()
        try:
            validator(model=str(weights))
            self.loader = validator.dataloader
            stats = validator.image_stats
            stats.save(cache_path)
            _write_json(metadata_path, expected)
            print(f"{tag}: validation {len(stats.image_names)} images, {len(stats.conf)} predictions, "
                  f"{time.perf_counter() - started:.1f}s", flush=True)
            return stats
        finally:
            del validator
            gc.collect()
            torch.cuda.empty_cache()

    def close(self):
        if self.loader is not None and hasattr(self.loader, "close"):
            self.loader.close()
        self.loader = None


def bootstrap_statistics(stats, *, n_bootstrap=500, confidence=0.95, seed=42):
    """Percentile bootstrap, sampling n images with replacement n_bootstrap times."""
    if n_bootstrap < 100 or not 0 < confidence < 1:
        raise ValueError("Use at least 100 bootstrap repetitions and 0 < confidence < 1")
    n = len(stats.image_names)
    # Canonical image ordering gives paired, identical resamples across checkpoints.
    canonical = np.argsort(stats.image_names, kind="stable")
    rng = np.random.default_rng(seed)
    samples = np.empty((n_bootstrap, len(METRICS)))
    for i in range(n_bootstrap):
        selected = canonical[rng.integers(0, n, size=n)]
        counts = np.bincount(selected, minlength=n)
        samples[i] = stats.evaluate(counts)
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(samples, [alpha, 1 - alpha], axis=0)
    return stats.evaluate(), lower, upper, samples


def checkpoint_jobs(run_root, experiment):
    """Build evaluation jobs within the experiment's epoch cap, including best weights."""
    from notebook_training import read_history, resolve_best_checkpoint

    run_root = Path(run_root)
    limit = int(experiment["epochs"])
    jobs = []
    for name in experiment["models"]:
        history = read_history(run_root / name, max_epochs=limit)
        jobs.append((name, "best", None, resolve_best_checkpoint(run_root / name, max_epochs=limit)))
        for epoch in history["epoch"].astype(int):
            jobs.append((name, f"epoch{epoch:02d}", int(epoch),
                         run_root / name / "weights" / f"epoch{epoch - 1}.pt"))
    return jobs


def compute_run_intervals(run_root, *, data_yaml, n_bootstrap=500, confidence=0.95,
                          seed=42, device=0, workers=0, cpu_jobs=3, output_dir=None,
                          exclude_images=(), from_cache=False, models=None, epoch_weights=None):
    """Evaluate best and per-epoch EMA checkpoints, then run paired image bootstrap.

    The returned tables contain one row per model/checkpoint/metric. Existing
    training artifacts are read only. Only the output directory and its cache are written.
    With from_cache, verified predictions from the original bootstrap are reused.
    epoch_weights can select specific saved epochs for a run with missing checkpoints.
    """
    run_root = Path(run_root).resolve()
    experiment = json.loads((run_root / "experiment.json").read_text(encoding="utf-8"))
    if models is not None:
        if not models or not set(models) <= experiment["models"].keys():
            raise ValueError("Requested models are missing from the experiment")
        experiment["models"] = {name: experiment["models"][name] for name in models}
    jobs = checkpoint_jobs(run_root, experiment)
    if epoch_weights is not None:
        available = {(name, epoch) for name, _, epoch, _ in jobs if epoch is not None}
        if not epoch_weights or not epoch_weights.keys() <= available:
            raise ValueError("Requested epochs are missing from the training history")
        jobs = [(name, tag, epoch, Path(epoch_weights.get((name, epoch), weights)))
                for name, tag, epoch, weights in jobs if epoch is None or (name, epoch) in epoch_weights]
    missing = [] if from_cache else [str(path) for _, _, _, path in jobs if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoints for per-epoch intervals:\n" + "\n".join(missing))
    if n_bootstrap < 100 or not 0 < confidence < 1 or cpu_jobs < 1:
        raise ValueError("Require n_bootstrap >= 100, 0 < confidence < 1, cpu_jobs >= 1")
    output_dir = run_root / "bootstrap" if output_dir is None else Path(output_dir).resolve()
    exclude_images = sorted(set(exclude_images))
    source_cache = run_root / "bootstrap/cache" if from_cache else output_dir / "cache"
    if from_cache and output_dir == run_root / "bootstrap":
        raise ValueError("Use a separate output directory when reusing a prediction cache")
    sample_cache = output_dir / "cache"
    sample_cache.mkdir(parents=True, exist_ok=True)
    collector = ValidationCollector(data_yaml, source_cache,
        imgsz=experiment["imgsz"], batch=experiment["batch"], device=device, workers=workers)
    settings = {"method": "image_percentile_bootstrap", "sampling": "with_replacement",
                "sample_size": "n_validation_images", "confidence": confidence,
                "n_bootstrap": n_bootstrap, "seed": seed, "pointwise_bands": True,
                "paired_resamples_across_checkpoints": True, "cpu_jobs": cpu_jobs,
                "data_signature": collector.data_signature, "inference": collector.args,
                "max_epochs": int(experiment["epochs"])}
    if exclude_images:
        settings["excluded_images"] = exclude_images
    _write_json(output_dir / "ci_config.json", settings)
    rows = []
    pending = {}
    completed = 0
    collected = 0
    expected_images = None

    def progress(status, current):
        _write_json(output_dir / "progress.json", {
            "status": status, "current": current, "checkpoints": len(jobs),
            "collected": collected, "bootstrap_completed": completed,
        })

    def save_rows():
        table = pd.DataFrame(rows)
        for kind, filename in (("best", "best_metrics_ci.csv"), ("epoch", "epoch_metrics_ci.csv")):
            selected = table[table["checkpoint"] == kind].sort_values(["model", "epoch", "metric"])
            temporary = output_dir / (filename + ".tmp")
            selected.to_csv(temporary, index=False)
            temporary.replace(output_dir / filename)

    def accept(job, result, expected, sample_path, meta_path, *, cached=False):
        nonlocal completed
        name, tag, epoch, _ = job
        point, lower, upper, samples = result
        if not cached:
            np.savez_compressed(sample_path, point=point, lower=lower, upper=upper, samples=samples)
            _write_json(meta_path, expected)
        for i, metric in enumerate(METRICS):
            rows.append({"model": name, "checkpoint": "best" if epoch is None else "epoch",
                         "epoch": epoch, "metric": metric, "estimate": point[i],
                         "ci_lower": lower[i], "ci_upper": upper[i], "confidence": confidence,
                         "n_bootstrap": n_bootstrap, "n_images": len(expected_images), "seed": seed})
        completed += 1
        save_rows()
        print(f"CI {completed}/{len(jobs)} {name} {tag}: "
              f"mAP50={point[2]:.4f} [{lower[2]:.4f}, {upper[2]:.4f}], "
              f"mAP50-95={point[3]:.4f} [{lower[3]:.4f}, {upper[3]:.4f}]", flush=True)
        progress("running", f"{name}_{tag}")

    def harvest():
        for future in list(pending):
            if future.done():
                job, expected, sample_path, meta_path = pending.pop(future)
                accept(job, future.result(), expected, sample_path, meta_path)

    progress("running", "starting")
    try:
        with ThreadPoolExecutor(max_workers=cpu_jobs) as pool:
            for job in jobs:
                name, tag, epoch, weights = job
                cache_tag = f"{name}_{tag}"
                progress("running", f"validation_{cache_tag}")
                stats_path = source_cache / f"{cache_tag}_image_stats.npz"
                if from_cache:
                    source_meta = json.loads(stats_path.with_suffix(".json").read_bytes())
                    source_sample = json.loads((source_cache / f"{cache_tag}_bootstrap.json").read_bytes())
                    stats_sha = _sha256(stats_path)
                    if (source_sample["stats_sha256"] != stats_sha
                            or source_meta["data_signature"] != collector.data_signature
                            or source_meta["args"] != collector.args
                            or (weights.is_file() and source_meta["checkpoint_sha256"] != _sha256(weights))):
                        raise ValueError(f"Stale original prediction cache: {cache_tag}")
                    full_stats = ImageStats.load(stats_path)
                else:
                    full_stats = collector.collect(weights, cache_tag)
                    stats_sha = _sha256(stats_path)
                stats = full_stats.exclude_images(exclude_images)
                collected += 1
                images = tuple(sorted(stats.image_names.tolist()))
                if expected_images is None:
                    expected_images = images
                elif expected_images != images:
                    raise ValueError("All checkpoints must use exactly the same validation images")
                sample_path = sample_cache / f"{cache_tag}_bootstrap.npz"
                meta_path = sample_path.with_suffix(".json")
                expected = {"stats_sha256": stats_sha, "n_bootstrap": n_bootstrap,
                            "confidence": confidence, "seed": seed, "schema_version": 1}
                if exclude_images:
                    expected["excluded_images"] = exclude_images
                if sample_path.is_file() and meta_path.is_file() and json.loads(meta_path.read_text(encoding="utf-8")) == expected:
                    with np.load(sample_path, allow_pickle=False) as cached:
                        result = tuple(cached[k] for k in ("point", "lower", "upper", "samples"))
                    accept(job, result, expected, sample_path, meta_path, cached=True)
                else:
                    future = pool.submit(bootstrap_statistics, stats,
                                         n_bootstrap=n_bootstrap, confidence=confidence, seed=seed)
                    pending[future] = job, expected, sample_path, meta_path
                harvest()
            for future in as_completed(list(pending)):
                job, expected, sample_path, meta_path = pending.pop(future)
                accept(job, future.result(), expected, sample_path, meta_path)
    except BaseException as error:
        progress("failed", f"{type(error).__name__}: {error}")
        raise
    finally:
        collector.close()
    progress("completed", "all")
    _write_json(output_dir / "validation_images.json", {"images": list(expected_images)})
    table = pd.DataFrame(rows)
    return {"best": table[table["checkpoint"] == "best"].copy(),
            "epochs": table[table["checkpoint"] == "epoch"].copy(), "settings": settings}


def plot_confidence_intervals(run_root, intervals, *, max_epochs=None, include_f1=False):
    """Draw annotated error bars and pointwise bands, optionally deriving cached F1."""
    import matplotlib.pyplot as plt

    run_root = Path(run_root)
    best, epochs = intervals["best"], intervals["epochs"]
    settings = intervals["settings"]
    if max_epochs is None:
        max_epochs = settings.get("max_epochs")
    if max_epochs is None:
        experiment_path = run_root / "experiment.json"
        if experiment_path.exists():
            max_epochs = int(json.loads(experiment_path.read_text(encoding="utf-8"))["epochs"])
    if max_epochs is not None:
        epochs = epochs[epochs["epoch"] <= max_epochs]
    if include_f1:
        best = add_f1_intervals(run_root, best)
        epochs = add_f1_intervals(run_root, epochs)
    confidence_label = f"{settings['confidence']:.0%}"
    order = best[best["metric"] == "mAP50-95"].sort_values("estimate", ascending=False)["model"].tolist()
    titles = {"precision": "Precision", "recall": "Recall", "mAP50": "mAP@50", "mAP50-95": "mAP@50–95", "F1": "F1"}
    metrics = (*METRICS, "F1") if "F1" in set(best["metric"]) else METRICS
    nrows = (len(metrics) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(13, 3.8 * nrows), squeeze=False,
                             constrained_layout=True)
    for ax, metric in zip(axes.flat, metrics):
        frame = best[best["metric"] == metric].set_index("model").loc[order]
        x = np.arange(len(order))
        ax.bar(x, frame["estimate"], width=0.58, color=["#377eb8", "#ff7f00", "#4daf4a"], alpha=0.8)
        # Draw endpoints directly: percentile bounds need not contain the point estimate.
        ax.vlines(x, frame["ci_lower"], frame["ci_upper"], color="black", linewidth=1.5)
        ax.hlines(frame["ci_lower"], x - 0.08, x + 0.08, color="black", linewidth=1.5)
        ax.hlines(frame["ci_upper"], x - 0.08, x + 0.08, color="black", linewidth=1.5)
        for pos, value, lower, upper in zip(x, frame["estimate"], frame["ci_lower"], frame["ci_upper"]):
            ax.text(pos, max(value, upper) + 0.018, format_ci_annotation(value, lower, upper),
                    ha="center", va="bottom", fontsize=10)
        ax.set_xticks(x, order)
        ax.set_ylim(0, max(0.15, frame[["estimate", "ci_upper"]].max().max() + 0.12))
        ax.set_title(titles[metric])
        ax.set_ylabel("VehiDE val")
        ax.grid(axis="y", alpha=0.25)
    for ax in axes.flat[len(metrics):]:
        ax.set_axis_off()
    fig.suptitle(f"Лучшие веса: {confidence_label} ДИ, bootstrap по изображениям "
                 f"({settings['n_bootstrap']} повторов)\n"
                 "upper — верхняя граница ДИ; lower — нижняя")
    fig.savefig(run_root / "comparison.png", dpi=150)
    fig.savefig(run_root / "bootstrap" / "comparison_ci.png", dpi=150)

    curve_metrics = ("mAP50", "mAP50-95", "F1") if "F1" in metrics else ("mAP50", "mAP50-95")
    curve_rows = 3 if "F1" in metrics else 2
    curves, axes = plt.subplots(curve_rows, 2, figsize=(13, 3.8 * curve_rows), constrained_layout=True)
    if "F1" in metrics:
        axes[2, 1].set_axis_off()
    for i, name in enumerate(order):
        color = plt.get_cmap("tab10")(i)
        history = pd.read_csv(run_root / name / "results.csv")
        history.columns = history.columns.str.strip()
        if max_epochs is not None:
            history = history[history["epoch"] <= max_epochs]
        for ax, column in zip(axes[0], ("train/box_loss", "val/box_loss")):
            ax.plot(history["epoch"], history[column], label=name, color=color)
            ax.set_title(column)
        for ax, metric in zip(axes.flat[2:], curve_metrics):
            frame = epochs[(epochs["model"] == name) & (epochs["metric"] == metric)].sort_values("epoch")
            if len(frame) != len(history):
                raise ValueError(f"Missing per-epoch intervals for {name}")
            ax.plot(frame["epoch"], frame["estimate"], label=name, color=color)
            ax.fill_between(frame["epoch"], frame["ci_lower"], frame["ci_upper"], color=color, alpha=0.18)
            ax.set_title(f"{titles[metric]}: {confidence_label} ДИ")
        for ax in axes.flat:
            if not ax.axison:
                continue
            ax.set_xlabel("Эпоха")
            if max_epochs is not None:
                ax.set_xlim(1 if max_epochs > 1 else 0, max_epochs)
            ax.grid(alpha=0.25)
            ax.legend()
    curves.suptitle("VehiDE val: интервалы отражают выбор изображений при фиксированных весах")
    curves.savefig(run_root / "training_curves.png", dpi=150)
    curves.savefig(run_root / "bootstrap" / "training_curves_ci.png", dpi=150)
    return fig, curves
