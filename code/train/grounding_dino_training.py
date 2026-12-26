"""Grounding DINO Base fine-tuning for the VeHiDE notebooks."""
import csv
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from grounding_dino_vehide import (
    DATA, MODEL_DIR, MODEL_ID, REVISION, ROOT, PROMPTS, DETAILED_PHRASES, detections,
    download, score_predictions, write_json,
)
import torch
import yaml
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from transformers.models.grounding_dino.modeling_grounding_dino import build_label_maps

# One dot-delimited phrase per YOLO id, including both kinds of lights.
PHRASES = ["missing car part", "tear", "dent", "scratch", "shattered glass",
           "hole", "broken headlight or taillight"]
CAPTION = ". ".join(PHRASES) + "."
OUTPUT = ROOT / "runs" / "grounding_dino_base"


@dataclass(frozen=True)
class Config:
    epochs: int = 5
    batch: int = 2
    accumulate: int = 4
    lr: float = 2e-5
    seed: int = 42
    short: int = 512
    long: int = 640
    save_steps: int = 250
    smoke: bool = False
    detailed: bool = False
    class_names: tuple[str, ...] = tuple(PROMPTS)

    def __post_init__(self):
        names = tuple(self.class_names)
        if not names or len(set(names)) != len(names) or set(names) - PROMPTS.keys():
            raise ValueError(f"Expected distinct VeHiDE class names, got {names}")
        object.__setattr__(self, "class_names", names)

    @property
    def phrases(self):
        descriptions = DETAILED_PHRASES if self.detailed else dict(zip(PROMPTS, PHRASES, strict=True))
        return [descriptions[key] for key in self.class_names]

    @property
    def caption(self):
        return ". ".join(self.phrases) + "."


def prepare(cfg):
    if min(cfg.epochs, cfg.batch, cfg.accumulate, cfg.lr, cfg.save_steps) <= 0:
        raise ValueError("Training settings must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Выберите ядро .venv-yolo с CUDA и перезапустите Run All.")
    classes = yaml.safe_load((DATA / "vehide.yaml").read_text(encoding="utf8"))["names"]
    if classes != dict(enumerate(PROMPTS)):
        raise ValueError("Unexpected class order")
    source_id = {name: i for i, name in classes.items()}
    target_id = {source_id[name]: i for i, name in enumerate(cfg.class_names)}
    report = json.loads((DATA / "loader_report.json").read_text())["splits"]
    splits = {}
    for split in ("train", "val"):
        info = report[split]
        excluded = set(info["excluded_images"])
        names = [Path(s).name for s in (DATA / f"{split}.txt").read_text().splitlines() if s]
        names = [n for n in names if n not in excluded]
        if len(names) != len(set(names)) or len(names) != info["loaded_images"]:
            raise ValueError(f"Loader report mismatch for {split}")
        if cfg.smoke:
            names = random.Random(cfg.seed).sample(names, 2*cfg.batch*cfg.accumulate if split == "train" else 12)
        items = []
        original_count = 0
        for name in names:
            path = DATA / "images" / split / name
            labels = DATA / "labels" / split / Path(name).with_suffix(".txt")
            if not path.is_file():
                raise FileNotFoundError(path)
            boxes = []
            for line in labels.read_text().splitlines():
                cls, cx, cy, w, h = map(float, line.split())
                if (cls not in classes or not (0 < w <= 1 and 0 < h <= 1)
                        or not (0 <= cx <= 1 and 0 <= cy <= 1)):
                    raise ValueError(f"Invalid box: {labels} {line}")
                original_count += 1
                if cls in target_id:
                    boxes.append((target_id[cls], cx, cy, w, h))
            # Keep negatives so false positives on other damage types count at validation.
            items.append((name, boxes))
        count = sum(len(b) for _, b in items)
        if not cfg.smoke and original_count != info["loaded_boxes"]:
            raise ValueError(f"Unexpected number of boxes in {split}: {original_count}")
        splits[split] = items
        print(f"{split}: {len(items)} изображений, {count} объектов, исключено JPEG: {len(excluded)}")
    if set(dict(splits["train"])) & set(dict(splits["val"])):
        raise ValueError("Overlapping splits")
    return splits


def load_base(cfg, source=MODEL_DIR):
    if source == MODEL_DIR and not all((source / f).is_file() for f in (
        "model.safetensors", "config.json", "preprocessor_config.json", "tokenizer_config.json",
        "tokenizer.json", "special_tokens_map.json", "vocab.txt"
    )):
        download()
    processor = AutoProcessor.from_pretrained(source, local_files_only=True, use_fast=False)
    processor.image_processor.size = {"shortest_edge": cfg.short, "longest_edge": cfg.long}
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        source, local_files_only=True, use_safetensors=True
    )
    model.model.backbone.requires_grad_(False)
    model.model.text_backbone.requires_grad_(False)
    ids = processor.tokenizer(cfg.caption, return_tensors="pt").input_ids
    if ids.shape[1] > model.config.max_text_len:
        raise ValueError("Prompt exceeds the Grounding DINO token limit")
    mapping = build_label_maps(torch.empty(1, 1, model.config.max_text_len), ids)[0]
    groups = [row.nonzero().flatten().tolist() for row in mapping]
    if len(groups) != len(cfg.phrases) or any(
        ids[0, g].tolist() != processor.tokenizer.encode(p, add_special_tokens=False)
        for g, p in zip(groups, cfg.phrases)
    ):
        raise ValueError("Class to token mapping failed")
    return model.cuda(), processor, groups


def batch_data(processor, items, split, seed=0, *, caption=CAPTION):
    rng = random.Random(seed)
    images, targets = [], []
    for name, labels in items:
        with Image.open(DATA / "images" / split / name) as file:
            image = file.convert("RGB")
        boxes = torch.tensor([b[1:] for b in labels], dtype=torch.float32).reshape(-1, 4)
        if split == "train" and rng.random() < 0.5:
            image = ImageOps.mirror(image)
            boxes[:, 0] = 1 - boxes[:, 0]
        images.append(image)
        targets.append({"boxes": boxes.cuda(), "class_labels": torch.tensor(
            [b[0] for b in labels], dtype=torch.long, device="cuda")})
    # YOLO coordinates are already normalized cx,cy,w,h on the unpadded image.
    inputs = processor(images=images, text=[caption]*len(items), return_tensors="pt")
    return inputs.to("cuda"), targets


def train_mode(model):
    model.train()
    model.model.backbone.eval()
    model.model.text_backbone.eval()


def training_loss(model, inputs, targets):
    from transformers.models.grounding_dino.modeling_grounding_dino import build_text_mask

    out = model(**inputs)
    # In transformers 4.57.3 with embedding_init_target=True, encoder_logits
    # scores learned queries, and encoder_pred_boxes is detached. Supervise
    # the actual top-k encoder proposals before detaching decoder references.
    logits = out.enc_outputs_class
    indices = logits.amax(-1).topk(model.config.num_queries, dim=1).indices.unsqueeze(-1)
    enc_logits = logits.gather(1, indices.expand(-1, -1, logits.shape[-1]))
    enc_boxes = out.enc_outputs_coord_logits.gather(1, indices.expand(-1, -1, 4)).sigmoid()
    loss, parts, _ = model.loss_function(
        out.logits, targets, model.device, out.pred_boxes, model.config,
        build_label_maps(out.logits, inputs.input_ids),
        build_text_mask(out.logits, inputs.attention_mask),
        encoder_logits=enc_logits, encoder_pred_boxes=enc_boxes,
    )
    return loss, parts


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


@torch.inference_mode()
def validate(model, processor, groups, items, cfg, run):
    model.eval()
    images, annotations = [], []
    path = run / "val_predictions.jsonl"
    with path.open("w", encoding="utf8") as stream:
        for start in tqdm(range(0, len(items), cfg.batch), desc="VeHiDE val", mininterval=3):
            subset = items[start:start + cfg.batch]
            inputs, _ = batch_data(processor, subset, "val", caption=cfg.caption)
            output = model(**inputs)
            for i, (name, boxes) in enumerate(subset):
                with Image.open(DATA / "images" / "val" / name) as source:
                    w, h = source.size
                image = dict(id=len(images)+1, file_name=name, width=w, height=h)
                images.append(image)
                for cls, x, y, bw, bh in boxes:
                    bbox = [(x-bw/2)*w, (y-bh/2)*h, bw*w, bh*h]
                    annotations.append(dict(id=len(annotations)+1, image_id=image["id"],
                        category_id=cls+1, bbox=bbox, area=bbox[2]*bbox[3], iscrowd=0))
                single = SimpleNamespace(logits=output.logits[i:i+1], pred_boxes=output.pred_boxes[i:i+1])
                preds = list(detections(single, groups, image))
                print(json.dumps(dict(image_id=image["id"], detections=preds)), file=stream)
    categories = [dict(id=i+1, name=name) for i, name in enumerate(cfg.class_names)]
    gt = run / "val_ground_truth.json"
    write_json(gt, dict(images=images, annotations=annotations, categories=categories))
    return score_predictions(gt, path)


def save_checkpoint(path, state, model, optimizer):
    # Frozen weights come from the pinned original checkpoint.
    params = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    temp = path.with_suffix(".tmp")
    torch.save(dict(state=state, params=params, optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), temp)
    temp.replace(path)


def restore(path, model, optimizer):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if params.keys() != saved["params"].keys():
        raise ValueError("Checkpoint parameters differ from the model")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved["params"][name])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved["state"]


def run_training(cfg, splits, run):
    from filelock import FileLock

    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run / "training.lock"), timeout=0):
        settings = asdict(cfg)
        if cfg.class_names == tuple(PROMPTS):
            settings.pop("class_names")  # Match existing seven-class checkpoints.
        else:
            settings["class_names"] = list(cfg.class_names)
        if not cfg.detailed:
            settings.pop("detailed")  # Preserve compatibility with existing short-prompt runs.
        experiment = dict(settings=settings, model=MODEL_ID, revision=REVISION, caption=cfg.caption,
                          classes=list(cfg.class_names), data_sha256=hashlib.sha256(
                              json.dumps(splits).encode()).hexdigest())
        config_path = run / "experiment.json"
        if config_path.exists() and json.loads(config_path.read_text()) != experiment:
            raise ValueError("Изменились настройки или данные. Задайте новый RUN_ID.")
        write_json(config_path, experiment)
        return _fit(cfg, splits, run)


def _fit(cfg, splits, run):
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    model, processor, groups = load_base(cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Обучаемых параметров: {sum(p.numel() for p in params):,}")
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
    last = run / "last.pt"
    state = dict(epoch=0, step=0, loss_sum=0., seen=0, best=-1., best_epoch=0, history=[])
    if last.exists():
        state = restore(last, model, optimizer)
        print(f"Завершено эпох: {state['epoch']}, шагов следующей эпохи: {state['step']}")
    chunk = cfg.batch * cfg.accumulate
    steps = math.ceil(len(splits["train"]) / chunk)
    total = cfg.epochs * steps
    warmup = min(250, int(total * 0.05))
    for epoch in range(state["epoch"], cfg.epochs):
        train_mode(model)
        items = splits["train"].copy()
        random.Random(cfg.seed + epoch).shuffle(items)
        progress = tqdm(range(state["step"], steps), initial=state["step"], total=steps,
                        desc=f"Эпоха {epoch+1}/{cfg.epochs}", mininterval=5)
        for step in progress:
            index = epoch * steps + step
            scale = ((index+1)/warmup if index < warmup else
                     0.55 + 0.45*math.cos(math.pi*(index-warmup)/(total-warmup)))
            optimizer.param_groups[0]["lr"] = lr = cfg.lr * scale
            group = items[step*chunk:(step+1)*chunk]
            optimizer.zero_grad(set_to_none=True)
            running = 0.
            for start in range(0, len(group), cfg.batch):
                subset = group[start:start+cfg.batch]
                inputs, targets = batch_data(processor, subset, "train", cfg.seed + index*chunk + start,
                                             caption=cfg.caption)
                loss, parts = training_loss(model, inputs, targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {index}: {parts}")
                (loss * (len(subset)/len(group))).backward()
                running += loss.item()*len(subset)
                del loss, parts
            torch.nn.utils.clip_grad_norm_(params, 0.1, error_if_nonfinite=True)
            optimizer.step()
            state["loss_sum"] += running
            state["seen"] += len(group)
            state["step"] = step+1
            progress.set_postfix(loss=f"{running/len(group):.3f}", lr=f"{lr:.2e}", refresh=False)
            if (step+1) % cfg.save_steps == 0 or step+1 == steps:
                save_checkpoint(last, state, model, optimizer)
                write_json(run / "status.json", dict(epoch=epoch+1, step=step+1, steps=steps,
                           loss=state["loss_sum"]/state["seen"], phase="train"))
        metrics = validate(model, processor, groups, splits["val"], cfg, run)
        summary = metrics[-1]
        row = dict(epoch=epoch+1, loss=state["loss_sum"]/state["seen"],
                   peak_GB=round(torch.cuda.max_memory_allocated()/1e9, 2),
                   **{k: summary[k] for k in ("precision", "recall", "AP50", "AP50_90")})
        print(row)
        if summary["AP50_90"] > state["best"]:
            best = run / "best"
            model.save_pretrained(best, safe_serialization=True)
            processor.save_pretrained(best)
            write_json(best / "classes.json", dict(zip(cfg.class_names, cfg.phrases, strict=True)))
            save_csv(run / "val_per_class.csv", metrics)
            state.update(best=summary["AP50_90"], best_epoch=epoch+1)
        state["history"].append(row)
        state.update(epoch=epoch+1, step=0, loss_sum=0., seen=0)
        save_csv(run / "results.csv", state["history"])
        save_checkpoint(last, state, model, optimizer)
    write_json(run / "status.json", dict(phase="completed", epochs=cfg.epochs,
               best_epoch=state["best_epoch"], best_AP50_90=state["best"]))
    return state["history"], state["best_epoch"]

