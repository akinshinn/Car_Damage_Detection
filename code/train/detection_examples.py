"""Validated YOLOv10s class examples from the selected comparison checkpoints."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import yaml

from training_comparison import CLASS_DESCRIPTIONS_RU, COLORS, _cached_samples, sha256
from validation_bootstrap import ImageStats


def box_iou_matrix(predicted, targets):
    """IoU of pixel xyxy boxes, with predictions on rows and targets on columns."""
    predicted = np.asarray(predicted, dtype=float).reshape(-1, 4)
    targets = np.asarray(targets, dtype=float).reshape(-1, 4)
    overlap = np.maximum(0, np.minimum(predicted[:, None, 2:], targets[None, :, 2:])
                         - np.maximum(predicted[:, None, :2], targets[None, :, :2])).prod(axis=2)
    pred_area = np.maximum(0, predicted[:, 2:] - predicted[:, :2]).prod(axis=1)
    target_area = np.maximum(0, targets[:, 2:] - targets[:, :2]).prod(axis=1)
    return overlap / np.maximum(pred_area[:, None] + target_area[None, :] - overlap, 1e-12)


def _class_boxes(label_path, class_id, size):
    labels = np.loadtxt(label_path, ndmin=2)
    labels = labels[labels[:, 0] == class_id, 1:5]
    xy, wh = labels[:, :2], labels[:, 2:]
    return np.column_stack((xy - wh / 2, xy + wh / 2)) * np.tile(size, 2)


def collect_yolov10_examples(runs, selected, per_class, output_dir, *, max_candidates=20):
    """Pick one successful shared validation example per class, caching predictions.

    Both modes must detect the same labelled object at IoU >= .50 and their
    reported confidence threshold. These are illustrative successful examples.
    Only the requested class is plotted; complete detector results are filtered
    after inference, without changing NMS or the checkpoint's confidence cutoff.
    """
    model_name = "YOLOv10s"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configurations, stats_by_mode, roots, weight_paths = {}, {}, {}, {}
    names = None
    for run in runs:
        chosen = selected[(selected["model"] == model_name) & (selected["mode"] == run.mode)]
        epochs = chosen["selected_epoch"].unique()
        if len(epochs) != 1:
            raise ValueError(f"Expected one YOLOv10s checkpoint for {run.mode}")
        epoch = int(epochs[0])
        _cached_samples(run, model_name, epoch)
        class_rows = per_class[(per_class["model"] == model_name) & (per_class["mode"] == run.mode)]
        thresholds = class_rows["confidence_threshold"].unique()
        if len(thresholds) != 1:
            raise ValueError(f"Expected one confidence threshold for {run.mode}")
        cfg = yaml.safe_load(Path(run.experiment["data_yaml"]).read_text(encoding="utf-8"))
        roots[run.mode] = Path(cfg["path"])
        run_names = ({int(key): value for key, value in run.classes.items()}
                     if isinstance(run.classes, dict) else dict(enumerate(run.classes)))
        if names is not None and names != run_names:
            raise ValueError("Class names differ between compared runs")
        names = run_names
        weights = run.path / model_name / "weights" / f"epoch{epoch - 1}.pt"
        weight_paths[run.mode] = weights
        stats_path = run.path / "bootstrap/cache" / f"{model_name}_epoch{epoch:02d}_image_stats.npz"
        stats_by_mode[run.mode] = ImageStats.load(stats_path)
        stats_metadata = json.loads(stats_path.with_suffix(".json").read_text(encoding="utf-8"))
        configurations[run.mode] = {"epoch": epoch, "weights": str(weights),
            "weights_sha256": stats_metadata["checkpoint_sha256"], "stats_sha256": sha256(stats_path),
            "confidence": float(thresholds[0]), "imgsz": int(run.experiment["imgsz"]),
            "nms_iou": float(run.ci_config["inference"]["iou"]),
            "max_det": int(run.ci_config["inference"]["max_det"])}
    if len(runs) != 2 or set(configurations) != {"transfer", "scratch"}:
        raise ValueError("Provide both transfer and scratch runs")
    expected = {"schema_version": 1, "model": model_name, "runs": configurations,
                "classes": {str(key): {"name": value, "description_ru": CLASS_DESCRIPTIONS_RU.get(value, "")}
                            for key, value in names.items()},
                "ultralytics": importlib.metadata.version("ultralytics"),
                "selection": "same-class same-object TP in both modes, IoU >= 0.50",
                "max_candidates": int(max_candidates)}
    manifest_path = output_dir / "examples.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("configuration") == expected
                and len(manifest.get("examples", [])) == len(names)
                and all(sha256(Path(item["image"])) == item["image_sha256"]
                        and sha256(Path(item["label"])) == item["label_sha256"]
                        for item in manifest["examples"])):
            return manifest

    missing = [str(path) for path in weight_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Для обновления примеров нужны веса выбранных эпох:\n" + "\n".join(missing))
    from ultralytics import YOLO
    models = {mode: YOLO(str(weights), task="detect") for mode, weights in weight_paths.items()}
    examples, used_images = [], set()
    for class_id, name in sorted(names.items()):
        scores = {}
        for mode, stats in stats_by_mode.items():
            valid = ((stats.pred_cls == class_id) & (stats.tp[:, 0] > 0)
                     & (stats.conf >= configurations[mode]["confidence"]))
            mode_scores = {}
            for index in np.flatnonzero(valid):
                image = str(stats.image_names[stats.pred_image[index]])
                mode_scores[image] = max(mode_scores.get(image, 0.0), float(stats.conf[index]))
            scores[mode] = mode_scores
        shared = (set(scores["transfer"]) & set(scores["scratch"])) - used_images
        candidates = sorted(shared, key=lambda image: (-min(scores[mode][image] for mode in scores), image))
        accepted = None
        for image_name in candidates[:max_candidates]:
            image_path = roots["transfer"] / "images/val" / image_name
            label_path = roots["transfer"] / "labels/val" / (Path(image_name).stem + ".txt")
            with Image.open(image_path) as source:
                size = ImageOps.exif_transpose(source).size
            targets = _class_boxes(label_path, class_id, size)
            if not len(targets):
                continue
            detections, overlaps = {}, {}
            for mode, model in models.items():
                settings = configurations[mode]
                result = model.predict(source=str(image_path), imgsz=settings["imgsz"],
                    conf=settings["confidence"], iou=settings["nms_iou"], max_det=settings["max_det"],
                    device="cpu", half=False, rect=True, batch=1, augment=False,
                    save=False, verbose=False)[0]
                boxes = result.boxes.xyxy.cpu().numpy()
                confidence = result.boxes.conf.cpu().numpy()
                keep = result.boxes.cls.cpu().numpy().astype(int) == class_id
                detections[mode] = (boxes[keep], confidence[keep])
                overlaps[mode] = box_iou_matrix(boxes[keep], targets)
            if any(not matrix.shape[0] for matrix in overlaps.values()):
                continue
            common_iou = np.minimum(overlaps["transfer"].max(axis=0), overlaps["scratch"].max(axis=0))
            target_index = int(common_iou.argmax())
            if common_iou[target_index] < 0.5:
                continue
            predictions = {}
            for mode, (boxes, confidence) in detections.items():
                index = int(overlaps[mode][:, target_index].argmax())
                predictions[mode] = {"box": boxes[index].astype(float).tolist(),
                    "confidence": float(confidence[index]), "iou": float(overlaps[mode][index, target_index])}
            accepted = {"class_id": class_id, "class_name": name,
                "description_ru": CLASS_DESCRIPTIONS_RU.get(name, ""),
                "image": str(image_path), "image_name": image_name, "image_sha256": sha256(image_path),
                "label": str(label_path), "label_sha256": sha256(label_path),
                "target_box": targets[target_index].tolist(), "predictions": predictions}
            break
        if accepted is None:
            raise ValueError(f"No shared verified example found for class {name}; tried {min(len(candidates), max_candidates)} images")
        examples.append(accepted)
        used_images.add(accepted["image_name"])
        print(f"YOLOv10s example {len(examples)}/{len(names)}: {name}", flush=True)
    manifest = {"configuration": expected, "examples": examples}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{"class_id": item["class_id"], "class_name": item["class_name"],
        "description_ru": item["description_ru"], "image": item["image"], "mode": mode,
        "epoch": configurations[mode]["epoch"], "confidence_threshold": configurations[mode]["confidence"],
        "confidence": prediction["confidence"], "IoU": prediction["iou"]}
        for item in examples for mode, prediction in item["predictions"].items()]).to_csv(
            output_dir / "examples.csv", index=False, encoding="utf-8-sig")
    return manifest


def plot_class_example(item, configurations):
    """Plot the same photo in both modes with a verified prediction and reference box."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    with Image.open(item["image"]) as source:
        photo = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, mode, title in zip(axes, ("transfer", "scratch"), ("Дообучение", "С нуля")):
        ax.imshow(photo)
        prediction = item["predictions"][mode]
        for box, color, style, width in ((item["target_box"], "#16a34a", "--", 2.5),
                                         (prediction["box"], COLORS[mode], "-", 2.5)):
            x1, y1, x2, y2 = box
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor=color, linestyle=style, linewidth=width))
        label = (f"{item['class_name']} · confidence {prediction['confidence']:.3f}\n"
                 f"{item['description_ru']}")
        ax.text(0.02, 0.98, label, transform=ax.transAxes, va="top", fontsize=10, color="white",
                bbox={"facecolor": COLORS[mode], "alpha": 0.9, "edgecolor": "none", "pad": 5})
        cfg = configurations[mode]
        ax.set_title(f"YOLOv10s · {title} · эпоха {cfg['epoch']}\n"
                     f"threshold {cfg['confidence']:.4f} · IoU с разметкой {prediction['iou']:.3f}", fontsize=11)
        ax.set_axis_off()
    fig.suptitle(f"{item['class_name']} — {item['description_ru']}", fontsize=14)
    fig.legend(handles=[Patch(facecolor="none", edgecolor="#16a34a", linestyle="--", label="Разметка"),
                        Patch(facecolor="none", edgecolor="#475569", label="Предсказание YOLOv10s")],
               loc="outside lower center", ncol=2, frameon=False)
    return fig
