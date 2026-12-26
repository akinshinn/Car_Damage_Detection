"""Compare saved transfer/scratch experiments without running training or inference."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from validation_bootstrap import (
    METRICS, F1_DEFINITION, ImageStats, add_f1_intervals, add_roc_auc_intervals,
    f1_score, format_ci_annotation, image_resample_weights, roc_auc_by_class,
)


MODELS = ("YOLOv8s", "YOLOv9s", "YOLOv10s")
LABELS = {"transfer": "Transfer learning", "scratch": "С нуля"}
COLORS = {"transfer": "#2563eb", "scratch": "#e87924"}
HISTORY_METRICS = {metric: f"metrics/{metric}(B)" for metric in METRICS}
ROC_AUC = "ROC-AUC"
PLOT_METRICS = ("mAP50", "mAP50-95", "precision", "recall", "F1", ROC_AUC)
# Russian meanings follow the damage class table in report/report.tex.
CLASS_DESCRIPTIONS_RU = {
    "mat_bo_phan": "Отсутствующая деталь автомобиля",
    "rach": "Разрыв материала детали",
    "mop_lom": "Вмятина, деформация поверхности",
    "tray_son": "Царапина, повреждение краски",
    "vo_kinh": "Разбитое стекло",
    "thung": "Отверстие, пробоина в детали",
    "be_den": "Разбитая фара или фонарь",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class SavedRun:
    path: Path
    mode: str
    epoch_cap: int
    experiment: dict
    summary: pd.DataFrame
    histories: dict
    raw_epochs: dict
    epoch_ci: pd.DataFrame
    best_ci: pd.DataFrame
    ci_config: dict
    images: tuple
    model_args: dict
    classes: object
    loader_report: dict

    @property
    def label(self):
        return LABELS[self.mode]

    @property
    def metrics(self):
        return (*METRICS, *(m for m in ("F1", ROC_AUC) if m in set(self.epoch_ci["metric"])))


def load_run(path, mode, *, max_epochs=60, include_f1=False, include_roc_auc=False):
    """Load the named experiment, keeping the raw files untouched."""
    path = Path(path).resolve()
    if mode not in LABELS or int(max_epochs) < 1:
        raise ValueError("Expected transfer/scratch and a positive epoch cap")
    required = ["experiment.json", "comparison.csv", "loader_report.json",
                "bootstrap/ci_config.json", "bootstrap/validation_images.json",
                "bootstrap/epoch_metrics_ci.csv", "bootstrap/best_metrics_ci.csv"]
    missing = [str(path / name) for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError("Не хватает результатов. Выполните обучение и ячейки ДИ "
                                "в исходном ноутбуке:\n" + "\n".join(missing))
    experiment = read_json(path / "experiment.json")
    if experiment.get("smoke_test"):
        raise ValueError("Smoke test нельзя использовать как основной эксперимент")
    if not set(MODELS).issubset(experiment["models"]):
        raise ValueError("В эксперименте нужны YOLOv8s, YOLOv9s и YOLOv10s")
    if mode == "scratch" and experiment.get("pretrained") is not False:
        raise ValueError("Эксперимент с нуля должен содержать pretrained=false")
    if mode == "transfer" and experiment.get("pretrained") is False:
        raise ValueError("Для transfer learning выбран эксперимент со случайными весами")
    cap = min(int(max_epochs), int(experiment["epochs"]))
    histories, raw_epochs, model_args = {}, {}, {}
    for model in MODELS:
        history = pd.read_csv(path / model / "results.csv")
        history.columns = history.columns.str.strip()
        if history.empty or history["epoch"].duplicated().any():
            raise ValueError(f"{model}: пустая история или повторяющиеся эпохи")
        raw_epochs[model] = int(history["epoch"].max())
        histories[model] = history[history["epoch"].between(1, cap)].sort_values("epoch").copy()
        if histories[model].empty:
            raise ValueError(f"{model}: нет истории в пределах {cap} эпох")
        model_args[model] = yaml.safe_load((path / model / "args.yaml").read_text(encoding="utf-8"))
    epoch_ci = pd.read_csv(path / "bootstrap/epoch_metrics_ci.csv")
    epoch_ci = epoch_ci[epoch_ci["epoch"].between(1, cap)].copy()
    if epoch_ci.duplicated(["model", "epoch", "metric"]).any():
        raise ValueError("В таблице ДИ повторяются модель/эпоха/метрика")
    images = tuple(sorted(read_json(path / "bootstrap/validation_images.json")["images"]))
    if not images or len(images) != len(set(images)):
        raise ValueError("Некорректный список валидационных изображений")
    data = yaml.safe_load(Path(experiment["data_yaml"]).read_text(encoding="utf-8"))
    best_ci = pd.read_csv(path / "bootstrap/best_metrics_ci.csv")
    if include_f1:
        epoch_ci = add_f1_intervals(path, epoch_ci)
        best_ci = add_f1_intervals(path, best_ci)
    run = SavedRun(path, mode, cap, experiment, pd.read_csv(path / "comparison.csv"),
                   histories, raw_epochs, epoch_ci, best_ci,
                   read_json(path / "bootstrap/ci_config.json"), images, model_args,
                   data["names"], read_json(path / "loader_report.json"))
    if include_roc_auc:
        run.epoch_ci = _add_roc_auc_intervals(run, run.epoch_ci)
        run.best_ci = _add_roc_auc_intervals(run, run.best_ci)
    return run


def validate_comparison(transfer, scratch):
    """Require identical data; expose other settings instead of hiding differences."""
    if (transfer.mode, scratch.mode) != ("transfer", "scratch"):
        raise ValueError("Передайте сначала transfer, затем scratch")
    for key in ("dataset", "annotation_sha256"):
        if not transfer.experiment.get(key) or transfer.experiment[key] != scratch.experiment.get(key):
            raise ValueError(f"Не совпадает датасет: {key}")
    if transfer.images != scratch.images or transfer.classes != scratch.classes:
        raise ValueError("Не совпадают изображения валидации или порядок классов")
    for split in ("train", "val"):
        left = transfer.loader_report["splits"][split]
        right = scratch.loader_report["splits"][split]
        for key in ("loaded_images", "loaded_boxes"):
            if left[key] != right[key]:
                raise ValueError(f"Не совпадает {split}/{key}")
        if sorted(left.get("excluded_images", [])) != sorted(right.get("excluded_images", [])):
            raise ValueError(f"Не совпадают исключённые изображения: {split}")
    inference_keys = ("split", "task", "imgsz", "batch", "rect", "conf", "iou",
                      "max_det", "nms", "fraction", "augment", "quantize")
    for key in inference_keys:
        if transfer.ci_config["inference"].get(key) != scratch.ci_config["inference"].get(key):
            raise ValueError(f"Не совпадают настройки оценки: {key}")
    for run in (transfer, scratch):
        if not set(run.epoch_ci["n_images"].unique()) == {len(run.images)}:
            raise ValueError("Число изображений в ДИ не совпадает с validation_images.json")
        for model in MODELS:
            for metric in run.metrics:
                observed = set(run.epoch_ci.loc[
                    (run.epoch_ci["model"] == model) & (run.epoch_ci["metric"] == metric), "epoch"])
                expected = set(run.histories[model]["epoch"])
                if not expected.issubset(observed):
                    raise ValueError(f"{run.label}, {model}: не рассчитаны ДИ для всех эпох")
    rows = []
    fields = {
        "Датасет": lambda r: r.experiment["dataset"],
        "Train: изображений": lambda r: r.loader_report["splits"]["train"]["loaded_images"],
        "Validation: изображений": lambda r: len(r.images),
        "Validation: объектов": lambda r: r.loader_report["splits"]["val"]["loaded_boxes"],
        "Классов": lambda r: len(r.classes),
        "Размер изображения": lambda r: r.experiment["imgsz"],
        "Batch": lambda r: r.experiment["batch"],
        "Seed обучения": lambda r: r.experiment["seed"],
        "Версия Ultralytics": lambda r: r.experiment["versions"]["ultralytics"],
        "Лимит эпох для отчёта": lambda r: r.epoch_cap,
        "SHA256 разметки train": lambda r: r.experiment["annotation_sha256"]["train"][:16],
        "SHA256 разметки val": lambda r: r.experiment["annotation_sha256"]["val"][:16],
    }
    for name, value in fields.items():
        left, right = value(transfer), value(scratch)
        rows.append({"Параметр": name, transfer.label: left, scratch.label: right,
                     "Совпадает": left == right})
    return pd.DataFrame(rows)


def training_setup(runs):
    rows = []
    for run in runs:
        for model in MODELS:
            args = run.model_args[model]
            rows.append({"Режим": run.label, "Модель": model,
                         "Эпох в файле": run.raw_epochs[model],
                         "Эпох в отчёте": int(run.histories[model]["epoch"].max()),
                         "Цель в args.yaml": args.get("epochs"),
                         **{key: args.get(key) for key in
                            ("pretrained", "optimizer", "lr0", "cos_lr", "close_mosaic", "patience")}})
    return pd.DataFrame(rows)


def common_epoch_budget(runs, requested=None):
    available = min(int(history["epoch"].max()) for run in runs for history in run.histories.values())
    budget = available if requested is None else int(requested)
    if not 1 <= budget <= available:
        raise ValueError(f"Общий бюджет должен быть от 1 до {available}")
    for run in runs:
        for model, history in run.histories.items():
            if not set(range(1, budget + 1)).issubset(set(history["epoch"])):
                raise ValueError(f"{run.label}, {model}: пропущены эпохи в общем бюджете")
    return budget


def select_budget_metrics(runs, budget):
    """Pick one checkpoint by validation mAP50-95 per model, then report all metrics."""
    common_epoch_budget(runs, budget)
    rows = []
    for run in runs:
        for model, history in run.histories.items():
            eligible = history[history["epoch"] <= budget]
            best = eligible.sort_values([HISTORY_METRICS["mAP50-95"], "epoch"]).iloc[-1]
            epoch = int(best["epoch"])
            selected = run.epoch_ci[(run.epoch_ci["model"] == model) & (run.epoch_ci["epoch"] == epoch)]
            if len(selected) != len(run.metrics) or set(selected["metric"]) != set(run.metrics):
                raise ValueError(f"Нет полного набора ДИ: {run.label}, {model}, эпоха {epoch}")
            for row in selected.to_dict("records"):
                rows.append({**row, "mode": run.mode, "method": run.label, "budget": int(budget),
                             "selected_epoch": epoch,
                             "weights": str(run.path / model / "weights" / f"epoch{epoch - 1}.pt")})
    return pd.DataFrame(rows)


def completed_run_metrics(runs):
    rows = []
    for run in runs:
        for row in run.summary.to_dict("records"):
            if row["model"] not in MODELS:
                continue
            if int(row["epochs_completed"]) > run.epoch_cap:
                raise ValueError(f"{run.label}: comparison.csv превышает лимит; "
                                 "обновите оценку в исходном ноутбуке обучения")
            values = {metric: row[metric] for metric in METRICS}
            if "F1" in run.metrics:
                values["F1"] = float(f1_score(row["precision"], row["recall"]))
            if ROC_AUC in run.metrics:
                values[ROC_AUC] = run.best_ci.loc[
                    (run.best_ci["model"] == row["model"]) & (run.best_ci["metric"] == ROC_AUC),
                    "estimate"].item()
            rows.append({"method": run.label, "model": row["model"],
                         "epochs_completed": int(row["epochs_completed"]),
                         **values,
                         "best_weights": row["best_weights"]})
    return pd.DataFrame(rows)


def _cached_samples(run, model, epoch):
    tag = f"{model}_epoch{epoch:02d}"
    cache = run.path / "bootstrap" / "cache"
    sample_path = cache / f"{tag}_bootstrap.npz"
    metadata = read_json(sample_path.with_suffix(".json"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Неизвестная версия bootstrap-кэша")
    for key in ("seed", "n_bootstrap", "confidence"):
        if metadata[key] != run.ci_config[key]:
            raise ValueError(f"Устаревший bootstrap-кэш: {tag}, {key}")
    stats_path = cache / f"{tag}_image_stats.npz"
    if metadata["stats_sha256"] != sha256(stats_path):
        raise ValueError(f"Изменились сохранённые предсказания: {tag}")
    inference_metadata = read_json(stats_path.with_suffix(".json"))
    weights = run.path / model / "weights" / f"epoch{epoch - 1}.pt"
    if weights.exists() and inference_metadata["checkpoint_sha256"] != sha256(weights):
        raise ValueError(f"Кэш относится к другим весам: {tag}")
    if inference_metadata["data_signature"] != run.ci_config["data_signature"]:
        raise ValueError(f"Кэш относится к другой валидации: {tag}")
    with np.load(stats_path, allow_pickle=False) as stats:
        if tuple(sorted(stats["image_names"].tolist())) != run.images:
            raise ValueError(f"В кэше другой список изображений: {tag}")
    with np.load(sample_path, allow_pickle=False) as saved:
        point, samples = saved["point"].copy(), saved["samples"].copy()
    if (samples.shape != (metadata["n_bootstrap"], len(METRICS))
            or point.shape != (len(METRICS),) or not np.isfinite(samples).all()):
        raise ValueError(f"Повреждён bootstrap-кэш: {tag}")
    return point, samples


def _class_names(run):
    return ({int(key): value for key, value in run.classes.items()}
            if isinstance(run.classes, dict) else dict(enumerate(run.classes)))


def _resample_weights(run):
    return image_resample_weights(len(run.images), run.ci_config["n_bootstrap"], run.ci_config["seed"])


def _add_roc_auc_intervals(run, table):
    return add_roc_auc_intervals(run.path, table, class_ids=_class_names(run))


def per_class_metrics(runs, selected):
    """Recompute class metrics for the same selected checkpoints from saved detections.

    P/R/F1 share the validator's confidence threshold selected over all classes.
    AP50 and AP50-95 use the full class PR curves. ROC-AUC uses image presence.
    """
    from ultralytics.utils.metrics import ap_per_class, smooth

    rows = []
    for run in runs:
        names = _class_names(run)
        for model in MODELS:
            chosen = selected[(selected["mode"] == run.mode) & (selected["model"] == model)]
            epochs = chosen["selected_epoch"].unique()
            if len(epochs) != 1:
                raise ValueError(f"Нужен один выбранный checkpoint: {run.label}, {model}")
            epoch = int(epochs[0])
            point, _ = _cached_samples(run, model, epoch)
            stats_path = run.path / "bootstrap/cache" / f"{model}_epoch{epoch:02d}_image_stats.npz"
            stats = ImageStats.load(stats_path)
            result = ap_per_class(stats.tp, stats.conf, stats.pred_cls, stats.target_cls, plot=False)
            precision, recall, f1, ap, class_ids = result[2:7]
            calculated = np.array([precision.mean(), recall.mean(), ap[:, 0].mean(), ap.mean()])
            expected = chosen.set_index("metric").loc[list(METRICS), "estimate"].to_numpy()
            if not (np.allclose(calculated, point, atol=1e-12, rtol=0)
                    and np.allclose(calculated, expected, atol=1e-12, rtol=0)):
                raise ValueError(f"Метрики классов отличаются от сводки: {run.label}, {model}")
            if not set(class_ids).issubset(names):
                raise ValueError(f"Неизвестные классы в кэше: {run.label}, {model}")
            threshold_index = int(smooth(result[9].mean(axis=0), 0.1).argmax())
            threshold = float(result[10][threshold_index])
            positions = {int(class_id): index for index, class_id in enumerate(class_ids)}
            auc = roc_auc_by_class(stats, names)
            if ROC_AUC in set(chosen["metric"]):
                np.testing.assert_allclose(np.mean(list(auc.values())),
                                           chosen.loc[chosen["metric"] == ROC_AUC, "estimate"].item(),
                                           atol=1e-12, rtol=0)
            for class_id, name in sorted(names.items()):
                target_mask = stats.target_cls == class_id
                index = positions.get(class_id)
                values = ({"precision": float(precision[index]), "recall": float(recall[index]),
                           "AP50": float(ap[index, 0]), "AP50-95": float(ap[index].mean()),
                           "F1": float(f1[index])} if index is not None else
                          {metric: np.nan for metric in ("precision", "recall", "AP50", "AP50-95", "F1")})
                rows.append({"model": model, "mode": run.mode, "method": run.label,
                             "selected_epoch": epoch, "confidence_threshold": threshold,
                             "class_id": class_id, "class_name": name,
                             "class_description_ru": CLASS_DESCRIPTIONS_RU.get(name, ""),
                             "n_images": int(np.unique(stats.target_image[target_mask]).size),
                             "n_objects": int(target_mask.sum()), ROC_AUC: float(auc[class_id][0]),
                             **values})
    return pd.DataFrame(rows)


def paired_differences(transfer, scratch, selected):
    """Paired percentile CIs for transfer - scratch, using the same sampled images."""
    if transfer.images != scratch.images:
        raise ValueError("Для парного bootstrap нужны одинаковые изображения")
    keys = ("method", "sampling", "sample_size", "seed", "n_bootstrap", "confidence")
    for key in keys:
        if transfer.ci_config[key] != scratch.ci_config[key]:
            raise ValueError(f"Bootstrap-выборки не парные: различается {key}")
    for run in (transfer, scratch):
        if not run.ci_config.get("paired_resamples_across_checkpoints"):
            raise ValueError("Не подтверждён единый порядок bootstrap-выборок")
    confidence = transfer.ci_config["confidence"]
    alpha = (1 - confidence) / 2
    metrics = (*METRICS, *(m for m in ("F1", ROC_AUC) if m in set(selected["metric"])))
    rows = []
    for model in MODELS:
        values = []
        for run in (transfer, scratch):
            chosen = selected[(selected["mode"] == run.mode) & (selected["model"] == model)]
            epochs = chosen["selected_epoch"].unique()
            if len(epochs) != 1:
                raise ValueError("Все метрики должны относиться к одному выбранному checkpoint")
            point, samples = _cached_samples(run, model, int(epochs[0]))
            if "F1" in metrics:
                point = np.append(point, f1_score(point[0], point[1]))
                samples = np.column_stack((samples, f1_score(samples[:, 0], samples[:, 1])))
            if ROC_AUC in metrics:
                epoch = int(epochs[0])
                path = run.path / "bootstrap/cache" / f"{model}_epoch{epoch:02d}_image_stats.npz"
                roc = roc_auc_by_class(ImageStats.load(path), _class_names(run), _resample_weights(run))
                macro = np.mean(list(roc.values()), axis=0)
                point = np.append(point, macro[0])
                samples = np.column_stack((samples, macro[1:]))
            estimates = chosen.set_index("metric").loc[list(metrics), "estimate"].to_numpy()
            np.testing.assert_allclose(point, estimates, atol=1e-12, rtol=0)
            values.append((point, samples))
        point = values[0][0] - values[1][0]
        samples = values[0][1] - values[1][1]
        lower, upper = np.nanquantile(samples, [alpha, 1 - alpha], axis=0)
        for index, metric in enumerate(metrics):
            rows.append({"model": model, "metric": metric, "difference": point[index],
                         "ci_lower": lower[index], "ci_upper": upper[index],
                         "confidence": confidence, "n_bootstrap": np.isfinite(samples[:, index]).sum()})
    return pd.DataFrame(rows)


def plot_budget_metrics(selected, *, metrics=None):
    import matplotlib.pyplot as plt

    if metrics is None:
        metrics = [metric for metric in PLOT_METRICS if metric in set(selected["metric"])]
    ncols = min(2, len(metrics))
    nrows = (len(metrics) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, 3.9 * nrows), squeeze=False,
                             layout="constrained")
    positions = np.arange(len(MODELS))
    for ax, metric in zip(axes.flat, metrics):
        for mode, offset in (("transfer", -0.19), ("scratch", 0.19)):
            data = selected[(selected["mode"] == mode) & (selected["metric"] == metric)].set_index("model").loc[list(MODELS)]
            x = positions + offset
            ax.bar(x, data["estimate"], width=0.34, color=COLORS[mode], alpha=0.85, label=LABELS[mode])
            ax.vlines(x, data["ci_lower"], data["ci_upper"], color="#172033", linewidth=1.4)
            for bound in ("ci_lower", "ci_upper"):
                ax.hlines(data[bound], x - 0.045, x + 0.045, color="#172033", linewidth=1.4)
            for pos, value, lower, upper in zip(x, data["estimate"], data["ci_lower"], data["ci_upper"]):
                ax.text(pos, max(value, upper) + 0.018, format_ci_annotation(value, lower, upper),
                        ha="center", va="bottom", fontsize=10)
        ax.set(xticks=positions, xticklabels=MODELS, title=metric,
               ylim=(0, float(selected.loc[selected["metric"] == metric, ["estimate", "ci_upper"]].max().max()) + 0.12))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(metrics):]:
        ax.set_axis_off()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    budget = int(selected["budget"].iloc[0])
    level = float(selected["confidence"].iloc[0])
    fig.suptitle(f"Лучший checkpoint в первых {budget} эпохах · {level:.0%} ДИ\n"
                 "upper — верхняя граница ДИ; lower — нижняя", fontsize=14)
    return fig


def plot_metric_curves(runs, *, max_epochs, budget, metrics=None):
    import matplotlib.pyplot as plt

    if metrics is None:
        metrics = ("mAP50", "mAP50-95", *(m for m in ("F1", ROC_AUC) if all(m in r.metrics for r in runs)))
    fig, axes = plt.subplots(len(metrics), 3, figsize=(16, 3.8 * len(metrics)), squeeze=False,
                             sharex=True, sharey="row", layout="constrained")
    for row, metric in enumerate(metrics):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for run in runs:
                data = run.epoch_ci[(run.epoch_ci["model"] == model) &
                                    (run.epoch_ci["metric"] == metric) &
                                    (run.epoch_ci["epoch"] <= max_epochs)].sort_values("epoch")
                x = data["epoch"].to_numpy()
                ax.plot(x, data["estimate"].to_numpy(), color=COLORS[run.mode], label=run.label)
                ax.fill_between(x, data["ci_lower"].to_numpy(), data["ci_upper"].to_numpy(),
                                color=COLORS[run.mode], alpha=0.17)
            ax.axvline(budget, color="#64748b", linestyle=":", linewidth=1)
            ax.set(title=f"{model} · {metric}", xlim=(1 if max_epochs > 1 else 0, max_epochs),
                   xlabel="Эпоха", ylabel=metric)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    level = float(runs[0].ci_config["confidence"])
    fig.suptitle(f"Валидация, полосы — поточечные {level:.0%} ДИ", fontsize=13)
    return fig


def plot_training_curves(runs, *, max_epochs, learning_rate=False):
    import matplotlib.pyplot as plt

    nrows = 1 if learning_rate else 2
    fig, axes = plt.subplots(nrows, 3, figsize=(16, 3.6 * nrows), squeeze=False,
                             sharex=True, layout="constrained")
    for col, model in enumerate(MODELS):
        for row in range(nrows):
            ax = axes[row, col]
            for run in runs:
                history = run.histories[model]
                history = history[history["epoch"] <= max_epochs]
                if learning_rate:
                    ax.plot(history["epoch"], history["lr/pg0"], color=COLORS[run.mode], label=run.label)
                else:
                    loss = ("box_loss", "cls_loss")[row]
                    for split, style in (("train", "--"), ("val", "-")):
                        ax.plot(history["epoch"], history[f"{split}/{loss}"], linestyle=style,
                                color=COLORS[run.mode], label=f"{run.label} · {split}")
            title = f"{model} · " + ("learning rate" if learning_rate else ("box loss", "class loss")[row])
            ax.set(title=title, xlabel="Эпоха", xlim=(1 if max_epochs > 1 else 0, max_epochs))
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Сохранённый learning rate" if learning_rate else "Потери на train и validation", fontsize=14)
    return fig


def plot_paired_differences(differences):
    import matplotlib.pyplot as plt

    metrics = ("mAP50", "mAP50-95", "F1") if "F1" in set(differences["metric"]) else ("mAP50", "mAP50-95")
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4), layout="constrained")
    positions = np.arange(len(MODELS))
    for ax, metric in zip(axes, metrics):
        data = differences[differences["metric"] == metric].set_index("model").loc[list(MODELS)]
        ax.axvline(0, color="#64748b", linestyle="--", linewidth=1)
        ax.hlines(positions, 100 * data["ci_lower"], 100 * data["ci_upper"], color=COLORS["transfer"], linewidth=2)
        ax.scatter(100 * data["difference"], positions, color=COLORS["transfer"], zorder=3)
        ax.set(yticks=positions, yticklabels=MODELS, title=metric,
               xlabel="Transfer learning − с нуля, процентных пунктов")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
    level = float(differences["confidence"].iloc[0])
    fig.suptitle(f"Разница метрик при общем бюджете · парный {level:.0%} bootstrap ДИ", fontsize=13)
    return fig
