"""Resume a VehiDE experiment and display live progress inside its Jupyter cell."""
from __future__ import annotations

from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
from html import escape
import json
import os
from pathlib import Path
import shutil
import time

import pandas as pd


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_history(model_dir, max_epochs=None):
    path = Path(model_dir) / "results.csv"
    if not path.is_file():
        return pd.DataFrame()
    history = pd.read_csv(path)
    history.columns = history.columns.str.strip()
    if max_epochs is not None:
        history = history[history["epoch"] <= max_epochs].copy()
    return history


def resolve_best_checkpoint(model_dir, max_epochs=None):
    """Select only a checkpoint trained within the requested epoch budget."""
    model_dir = Path(model_dir)
    history = read_history(model_dir)
    best = model_dir / "weights" / "best.pt"
    exceeds_limit = (max_epochs is not None and not history.empty
                     and history["epoch"].max() > max_epochs)
    if best.is_file() and not exceeds_limit:
        return best.resolve()
    if max_epochs is not None:
        history = history[history["epoch"] <= max_epochs]
    if history.empty:
        raise FileNotFoundError(f"Нет истории для выбора checkpoint: {model_dir}")
    chosen = history.sort_values(["metrics/mAP50-95(B)", "epoch"]).iloc[-1]
    epoch = int(chosen["epoch"])
    path = model_dir / "weights" / f"epoch{epoch - 1}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Нет checkpoint лучшей эпохи {epoch} в пределах лимита: {path}")
    return path.resolve()


def epoch_limited_resume_trainer():
    """Ultralytics otherwise restores the old epochs value when resume=True."""
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class EpochLimitedTrainer(DetectionTrainer):
        def check_resume(self, overrides):
            requested = (overrides or {}).get("epochs")
            # Keep the parent's restore path, without its 'ignored epochs' warning.
            restored_overrides = {k: v for k, v in (overrides or {}).items() if k != "epochs"}
            super().check_resume(restored_overrides)
            if self.resume and requested is not None:
                if not 0 < int(requested) <= self.args.epochs:
                    raise ValueError("Resume может сохранить или уменьшить исходный лимит эпох.")
                self.args.epochs = int(requested)

    return EpochLimitedTrainer


def checkpoint_info(path):
    """Read only our locally generated Ultralytics checkpoints, on CPU."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    try:
        args = ckpt.get("train_args") or {}
        if not args or (ckpt.get("model") is None and ckpt.get("ema") is None):
            raise ValueError(f"Не checkpoint Ultralytics: {path}")
        return {
            "epoch": int(ckpt.get("epoch", -1)), "epochs": int(args.get("epochs", 0)),
            "has_optimizer": ckpt.get("optimizer") is not None,
            "patience": int(args.get("patience", 0)),
            "best_epoch": int((ckpt.get("stopper") or {}).get("best_epoch", 0)),
            "data": str(args.get("data", "")),
            "pretrained": args.get("pretrained"),
        }
    finally:
        del ckpt
        gc.collect()


@dataclass
class ModelPlan:
    model: str
    action: str
    completed_epochs: int
    target_epochs: int
    checkpoint: Path | None = None
    fallback: bool = False


def inspect_model(run_root, model, epochs):
    model_dir = Path(run_root) / model
    history = read_history(model_dir)
    history_epoch = int(history["epoch"].max()) if not history.empty else 0
    weights = model_dir / "weights"
    candidates = [weights / "last.pt"]
    candidates += sorted(weights.glob("epoch*.pt"),
                         key=lambda path: int(path.stem.removeprefix("epoch")), reverse=True)
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        if history_epoch:
            raise FileNotFoundError(f"{model}: есть results.csv, но нет checkpoint для продолжения.")
        return ModelPlan(model, "start", 0, epochs)
    failures = []
    for path in existing:
        try:
            info = checkpoint_info(path)
        except Exception as error:
            failures.append(f"{path.name}: {type(error).__name__}")
            continue
        if info["epochs"] < epochs:
            raise ValueError(f"{model}: checkpoint рассчитан на {info['epochs']} эпох, в настройках {epochs}. "
                             "Для изменения цели создайте новый RUN_ID.")
        done = info["epoch"] + 1 if info["epoch"] >= 0 else history_epoch
        early_stopped = (info["patience"] > 0 and info["best_epoch"] > 0
                         and done - info["best_epoch"] >= info["patience"])
        finished = not info["has_optimizer"] or done >= epochs or early_stopped
        action = "evaluate" if finished else "resume"
        if finished and (Path(run_root) / "comparison.csv").is_file():
            summary = pd.read_csv(Path(run_root) / "comparison.csv")
            selected = summary[summary["model"] == model]
            if not selected.empty and (weights / "best.pt").is_file():
                row = selected.iloc[-1]
                # Old 100-epoch results cannot be reused as a 60-epoch evaluation.
                if int(row.get("epochs_completed", history_epoch)) <= epochs:
                    action = "complete"
        return ModelPlan(model, action, min(done, epochs), epochs, path, path.name != "last.pt")
    raise RuntimeError(f"{model}: не удалось прочитать checkpoint. " + "; ".join(failures))


def training_plan(run_root, models, epochs, *, initialization="pretrained", weights_root=None):
    labels = {"start": "С нуля: случайные веса" if initialization == "scratch" else "Начать с предобученных весов",
              "resume": "Продолжить checkpoint",
              "evaluate": "Обучение завершено: оценить лучшие веса", "complete": "Готово: пропустить"}
    rows = []
    for model in models:
        plan = inspect_model(run_root, model, epochs)
        display_checkpoint = (resolve_best_checkpoint(Path(run_root) / model, epochs)
                              if plan.action in {"evaluate", "complete"} else plan.checkpoint)
        initial = "YAML: случайная инициализация" if initialization == "scratch" else "COCO pretrained"
        if weights_root is not None and initialization == "pretrained":
            initial = str(Path(weights_root) / models[model])
        rows.append({"Модель": model, "Действие": labels[plan.action],
                     "Сохранено эпох": plan.completed_epochs,
                     "Следующая эпоха": plan.completed_epochs + 1 if plan.action in {"start", "resume"} else None,
                     "Цель": epochs, "Checkpoint": str(display_checkpoint or initial),
                     "Резервный checkpoint": plan.fallback})
    return pd.DataFrame(rows)


def reconcile_history(model_dir, completed_epochs):
    """A power loss can leave the CSV one epoch ahead of the saved optimizer."""
    model_dir = Path(model_dir)
    history = read_history(model_dir)
    if history.empty or history["epoch"].max() <= completed_epochs:
        return
    path = model_dir / "results.csv"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    shutil.copy2(path, model_dir / f"results_before_resume_{stamp}.csv")
    kept = history[history["epoch"] <= completed_epochs]
    temporary = path.with_suffix(".csv.tmp")
    kept.to_csv(temporary, index=False)
    temporary.replace(path)


class ExperimentLock(AbstractContextManager):
    """OS-managed lock: a kernel crash releases it, so a stale file cannot block resume."""
    def __init__(self, run_root):
        self.path = Path(run_root) / ".training.lock"
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close()
            self.stream = None
            raise RuntimeError("Для этого эксперимента уже работает обучение в другом ядре. "
                               "Продолжайте в запущенной ячейке или остановите её кнопкой Interrupt.") from error
        return self

    def __exit__(self, *args):
        if self.stream is not None:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


class LiveProgress:
    """HTML progress bars and epoch charts, without an ipywidgets dependency."""
    def __init__(self, run_root, models, epochs, enabled=True):
        self.run_root, self.models, self.epochs = Path(run_root), list(models), epochs
        self.enabled = enabled
        self.handle = self.chart_handle = None
        self.last_draw = 0.0

    def render_html(self, state):
        model = state.get("model", "")
        batch, total = int(state.get("batch", 0)), max(1, int(state.get("batches", 1)))
        epoch = min(self.epochs, int(state.get("epoch", 0)))
        latest = {}
        history = read_history(self.run_root / model, self.epochs) if model in self.models else pd.DataFrame()
        if not history.empty:
            latest = history.iloc[-1].to_dict()
        score = latest.get("metrics/mAP50-95(B)")
        ap50 = latest.get("metrics/mAP50(B)")
        scores = (f"Последняя валидация: mAP@50 = {ap50:.4f}; mAP@50–95 = {score:.4f}"
                  if ap50 is not None and score is not None else "Ожидание первой валидации")
        loss = "; ".join(f"{escape(key)}={value:.4f}" for key, value in state.get("losses", {}).items())
        phase = escape(state.get("phase", state.get("status", "")))
        return (
            '<div style="font-family:system-ui;max-width:960px;padding:14px;border:1px solid #aaa;border-radius:8px">'
            f'<b>{escape(model)} · {phase}</b><br>'
            f'Эпоха {epoch}/{self.epochs} · модель {self.models.index(model) + 1 if model in self.models else 0}/{len(self.models)}<br>'
            f'<progress value="{epoch}" max="{self.epochs}" style="width:100%;height:18px"></progress><br>'
            f'Батч {batch}/{total} ({min(100, 100 * batch / total):.1f}%)<br>'
            f'<progress value="{batch}" max="{total}" style="width:100%;height:18px"></progress><br>'
            f'{scores}<br>{loss}<br>'
            f'<small>Чекпоинты: {escape(str(self.run_root / model / "weights"))}</small></div>'
        )

    def update(self, state, *, force=False, charts=False):
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and now - self.last_draw < 2:
            return
        self.last_draw = now
        from IPython.display import HTML, display
        content = HTML(self.render_html(state))
        if self.handle is None:
            self.handle = display(content, display_id=True)
        else:
            self.handle.update(content)
        if charts:
            self.draw_charts()

    def draw_charts(self, save_path=None):
        import matplotlib.pyplot as plt
        from IPython.display import display
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
        columns = ("train/box_loss", "val/box_loss", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
        for model in self.models:
            history = read_history(self.run_root / model, self.epochs)
            if history.empty:
                continue
            for ax, column in zip(axes.flat, columns):
                if column in history:
                    ax.plot(history["epoch"], history[column], label=model)
        for ax, column in zip(axes.flat, columns):
            ax.set_title(column)
            ax.set_xlabel("Эпоха")
            ax.set_xlim(1 if self.epochs > 1 else 0, self.epochs)
            ax.grid(alpha=0.25)
            if ax.lines:
                ax.legend()
        fig.suptitle("Текущий прогресс: графики обновляются после каждой сохранённой эпохи")
        if save_path is not None:
            fig.savefig(save_path, dpi=150)
        if self.chart_handle is None:
            self.chart_handle = display(fig, display_id=True)
        else:
            self.chart_handle.update(fig)
        plt.close(fig)


class TrainingProgress:
    def __init__(self, run_root, model, epochs, display, *, initialization="pretrained", source=None):
        self.run_root, self.model, self.epochs, self.display = Path(run_root), model, epochs, display
        self.trainer = None
        self.batch = self.val_batch = 0
        self.current_epoch = 0
        self.last_saved_epoch = 0
        self.last_status_write = 0.0
        self.initialization, self.source = initialization, source

    def publish(self, phase, *, batch=0, batches=1, force=False, charts=False, losses=None):
        epoch = min(self.epochs, self.current_epoch)
        state = {"status": "training", "phase": phase, "model": self.model,
                 "epoch": epoch, "epochs": self.epochs, "batch": batch, "batches": batches,
                 "pid": os.getpid(), "updated_utc": datetime.now(timezone.utc).isoformat()}
        if losses:
            state["losses"] = losses
        now = time.monotonic()
        if force or now - self.last_status_write >= 2:
            write_json(self.run_root / "status.json", state)
            self.last_status_write = now
        self.display.update(state, force=force, charts=charts)

    def train_start(self, trainer):
        self.trainer = trainer
        self.current_epoch = trainer.start_epoch + 1
        if self.initialization == "scratch":
            if trainer.args.pretrained is not False:
                raise RuntimeError("Обучение с нуля требует pretrained=False.")
            audit_path = self.run_root / self.model / "initialization.json"
            if not audit_path.exists():
                first = next(trainer.model.parameters()).detach().float().cpu().numpy()
                write_json(audit_path, {
                    "initialization": "scratch", "source_yaml": self.source,
                    "pretrained": False, "start_epoch": trainer.start_epoch,
                    "seed": trainer.args.seed, "classes": trainer.data["names"],
                    "parameters": sum(p.numel() for p in trainer.model.parameters()),
                    "first_parameter_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
                })
        self.publish("Подготовка обучения", force=True, charts=True)

    def epoch_start(self, trainer):
        self.trainer = trainer
        self.current_epoch = trainer.epoch + 1
        self.batch = 0
        self.publish("Обучение", batches=len(trainer.train_loader), force=True)

    def batch_end(self, trainer):
        self.batch += 1
        # Transfer loss scalars only when the UI is about to refresh.
        losses = None
        if time.monotonic() - self.display.last_draw >= 2:
            values = getattr(trainer, "tloss", None)
            if isinstance(values, dict):
                losses = {key: float(value.detach().cpu()) if hasattr(value, "detach") else float(value)
                          for key, value in values.items()}
        self.publish("Обучение", batch=self.batch, batches=len(trainer.train_loader), losses=losses)

    def val_start(self, validator):
        self.val_batch = 0
        self.publish("Валидация", batches=len(validator.dataloader), force=True)

    def val_end_batch(self, validator):
        self.val_batch += 1
        self.publish("Валидация", batch=self.val_batch, batches=len(validator.dataloader))

    def fit_end(self, trainer):
        history = read_history(self.run_root / self.model)
        if history.empty:
            return
        done = int(history["epoch"].max())
        if done != self.last_saved_epoch:
            self.last_saved_epoch = done
            row = history.iloc[-1]
            print(f"{self.model}: сохранена эпоха {done}/{self.epochs}; "
                  f"mAP@50={row['metrics/mAP50(B)']:.4f}; mAP@50–95={row['metrics/mAP50-95(B)']:.4f}", flush=True)
            self.publish("Эпоха сохранена", batch=len(trainer.train_loader),
                         batches=len(trainer.train_loader), force=True, charts=True)

    def attach(self, model):
        for event, callback in {
            "on_train_start": self.train_start, "on_train_epoch_start": self.epoch_start,
            "on_train_batch_end": self.batch_end, "on_val_start": self.val_start,
            "on_val_batch_end": self.val_end_batch, "on_fit_epoch_end": self.fit_end,
        }.items():
            model.add_callback(event, callback)


def run_training(run_root, *, data_yaml, weights_root=None, models, classes, epochs=50,
                 imgsz=640, batch=16, seed=42, patience=10, workers=4, device=0,
                 preview_paths=None, show_progress=True, initialization="pretrained"):
    """Resume unfinished models, skip completed ones, and start the pending models."""
    import torch
    from ultralytics import YOLO

    if initialization not in {"pretrained", "scratch"}:
        raise ValueError("initialization must be 'pretrained' or 'scratch'")
    if initialization == "scratch" and any(Path(str(source)).suffix.lower() not in {".yaml", ".yml"} for source in models.values()):
        raise ValueError("Для обучения с нуля укажите YAML-архитектуры, например yolov8s.yaml.")
    if initialization == "pretrained" and weights_root is None:
        raise ValueError("weights_root is required for pretrained initialization")
    run_root, data_yaml = Path(run_root), Path(data_yaml).resolve()
    weights_root = Path(weights_root) if weights_root is not None else None
    live = LiveProgress(run_root, models, epochs, enabled=show_progress)
    summary_path = run_root / "comparison.csv"
    rows = pd.read_csv(summary_path).to_dict("records") if summary_path.exists() else []
    trained_weights = {row["model"]: row["best_weights"] for row in rows}
    with ExperimentLock(run_root):
        write_json(run_root / "training_session.json", {
            "pid": os.getpid(), "mode": "interactive_notebook", "started_utc": datetime.now(timezone.utc).isoformat()})
        for name, weight_name in models.items():
            model = best_model = None
            plan = inspect_model(run_root, name, epochs)
            if initialization == "scratch" and plan.checkpoint is not None:
                if checkpoint_info(plan.checkpoint)["pretrained"] is not False:
                    raise ValueError(f"{name}: checkpoint не относится к обучению с нуля.")
            model_dir = run_root / name
            if plan.action == "complete":
                print(f"{name}: уже завершена, обучение пропущено.", flush=True)
                continue
            progress = TrainingProgress(run_root, name, epochs, live, initialization=initialization, source=weight_name)
            progress.current_epoch = plan.completed_epochs
            try:
                if plan.action == "resume":
                    info = checkpoint_info(plan.checkpoint)
                    if Path(info["data"]).resolve() != data_yaml:
                        raise ValueError("Датасет checkpoint отличается от текущего VehiDE YAML.")
                    reconcile_history(model_dir, plan.completed_epochs)
                    print(f"{name}: продолжение с эпохи {plan.completed_epochs + 1}/{epochs}; "
                          f"checkpoint {plan.checkpoint.name}", flush=True)
                    model = YOLO(str(plan.checkpoint), task="detect")
                    progress.attach(model)
                    resume_kwargs = dict(resume=True, data=str(data_yaml), device=device, workers=workers,
                                         patience=patience, save_period=1, plots=True,
                                         save_dir=str(model_dir.resolve()), verbose=False)
                    if info["epochs"] > epochs:
                        resume_kwargs.update(epochs=epochs, trainer=epoch_limited_resume_trainer())
                    model.train(**resume_kwargs)
                elif plan.action == "start":
                    if initialization == "scratch":
                        print(f"{name}: с нуля, {weight_name}, случайные веса, до {epochs} эпох.", flush=True)
                        torch.manual_seed(seed)
                        model = YOLO(str(weight_name), task="detect")
                        if model.ckpt:
                            raise RuntimeError("Ожидалась YAML-архитектура без загруженного checkpoint.")
                    else:
                        print(f"{name} · начальные веса {weights_root / weight_name} · до {epochs} эпох.", flush=True)
                        model = YOLO(str(weights_root / weight_name), task="detect")
                    progress.attach(model)
                    model.train(
                        data=str(data_yaml), task="detect", epochs=epochs, imgsz=imgsz,
                        batch=batch, device=device, workers=workers, seed=seed,
                        deterministic=True, pretrained=initialization != "scratch", freeze=0, fraction=1.0,
                        optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005,
                        warmup_epochs=1.0, cos_lr=True, patience=patience,
                        mosaic=1.0, close_mosaic=min(3, epochs), mixup=0.0,
                        degrees=0.0, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.0,
                        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                        amp=True, cache=False, val=True, save=True, save_period=1,
                        plots=True, project=str(run_root), name=name,
                        exist_ok=True, verbose=False,
                    )
                best_path = resolve_best_checkpoint(model_dir, max_epochs=epochs)
                if not best_path.is_file():
                    raise FileNotFoundError(f"Нет лучших весов после обучения: {best_path}")
                # Close both persistent loaders before allocating the standalone validation loader.
                if model is not None:
                    for key in ("train_loader", "test_loader"):
                        loader = getattr(model.trainer, key, None)
                        if loader is not None and hasattr(loader, "close"):
                            loader.close()
                    del model
                    model = None
                    progress.trainer = None
                    gc.collect()
                    torch.cuda.empty_cache()
                best_model = YOLO(str(best_path), task="detect")
                if best_model.names != dict(enumerate(classes)):
                    raise ValueError("Классы checkpoint отличаются от семи классов VehiDE.")
                best_model.add_callback("on_val_start", progress.val_start)
                best_model.add_callback("on_val_batch_end", progress.val_end_batch)
                metrics = best_model.val(data=str(data_yaml), split="val", imgsz=imgsz, batch=batch,
                    device=device, workers=workers, plots=True, verbose=False,
                    project=str(run_root / "validation"), name=name, exist_ok=True)
                history = read_history(model_dir, epochs)
                row = {"model": name, "epochs_completed": int(history["epoch"].max()),
                       "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                       "mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map),
                       "train_minutes": round(float(history["time"].max()) / 60, 2),
                       "best_weights": str(best_path)}
                rows = [old for old in rows if old["model"] != name] + [row]
                temporary = summary_path.with_suffix(".csv.tmp")
                pd.DataFrame(rows).to_csv(temporary, index=False)
                temporary.replace(summary_path)
                trained_weights[name] = str(best_path)
                per_class = []
                for i, class_id in enumerate(metrics.box.ap_class_index):
                    p, r, ap50, ap = metrics.box.class_result(i)
                    per_class.append({"class_id": int(class_id), "class": classes[int(class_id)],
                                      "precision": float(p), "recall": float(r),
                                      "mAP50": float(ap50), "mAP50-95": float(ap)})
                pd.DataFrame(per_class).to_csv(model_dir / "val_per_class.csv", index=False)
                if preview_paths:
                    best_model.predict(source=preview_paths, imgsz=imgsz, conf=0.25, device=device,
                        save=True, verbose=False, project=str(run_root / "predictions"), name=name, exist_ok=True)
                write_json(run_root / "status.json", {"status": "model_completed", **row})
                print(f"{name}: обучение и оценка завершены.", flush=True)
            except KeyboardInterrupt:
                history = read_history(model_dir, epochs)
                done = int(history["epoch"].max()) if not history.empty else 0
                state = {"status": "interrupted", "phase": "Остановлено: можно продолжить эту же ячейку",
                         "model": name, "epoch": done, "epochs": epochs,
                         "updated_utc": datetime.now(timezone.utc).isoformat()}
                write_json(run_root / "status.json", state)
                live.update(state, force=True, charts=True)
                print("Обучение остановлено. При повторном запуске используется последний сохранённый checkpoint.", flush=True)
                raise
            except Exception as error:
                write_json(run_root / "status.json", {"status": "failed", "model": name,
                    "error_type": type(error).__name__, "error": str(error)})
                raise
            finally:
                if model is not None:
                    for key in ("train_loader", "test_loader"):
                        with suppress(Exception):
                            loader = getattr(model.trainer, key, None)
                            if loader is not None and hasattr(loader, "close"):
                                loader.close()
                del model, best_model
                gc.collect()
                torch.cuda.empty_cache()
        write_json(run_root / "trained_weights.json", trained_weights)
        final = {"status": "completed", "phase": "Обучение и валидация завершены", "model": list(models)[-1],
                 "epoch": epochs, "epochs": epochs, "models": list(trained_weights),
                 "comparison": str(summary_path)}
        write_json(run_root / "status.json", final)
        live.update(final, force=True, charts=True)
    return pd.DataFrame(rows), trained_weights
