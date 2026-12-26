"""Dataset and checkpoint checks for the three-stage YOLOv10s comparison."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from train import merged_validation as mv
from train import vehide_validation as vv


RUN = mv.PROJECT / "runs/total/yolov10s_from_merged_best_7classes_50e_seed42"
WEIGHTS = RUN / "YOLOv10s/weights/best.pt"
VAL_OUT = mv.PROJECT / "runs/vehide_comparison/total_val"


def manifest(root):
    with (root / "audit/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def total_config():
    exp = mv.read(RUN / "experiment.json")
    path = Path(exp["data_yaml"])
    cfg = yaml.safe_load(path.read_bytes())
    root = Path(cfg["path"])
    status = mv.read(RUN / "status.json")
    mv.check(status["status"] == "completed" and status["epoch"] == exp["epochs"], status)
    mv.check(cfg["names"] == dict(enumerate(mv.NAMES)), "Unexpected Total classes")
    mv.check(Path(exp["initial_weights"]) == mv.WEIGHTS["merged"]
             and mv.sha(mv.WEIGHTS["merged"]) == exp["initial_weights_sha256"],
             "Unexpected starting weights for Total")
    for file, key in [(path, "yaml_sha256"), (root / cfg["val"], "val_sha256"),
                      (root / "audit/manifest.csv", "manifest_sha256"),
                      (mv.RUN / "val.txt", "source_val_sha256")]:
        mv.check(mv.sha(file) == exp[key], file)
    return path, cfg, root


def vehide_validation():
    retained, excluded = vv.matched_validation()
    _, _, root = total_config()
    train_hashes = {r["sha256"] for r in manifest(root) if r["split"] == "train"}
    mv.check(not train_hashes.intersection(retained.values()),
             "A VehiDE validation image matches an image used to train Total")
    return retained, excluded


def total_validation():
    """Allow reuse of the 18k curves only if files and labels match Total val."""
    path, cfg, root = total_config()
    original = [Path(p) for p in (mv.RUN / "val.txt").read_text(encoding="utf-8").splitlines() if p]
    actual = [Path(p) for p in (root / cfg["val"]).read_text(encoding="utf-8").splitlines() if p]
    names = [p.name for p in actual]
    mv.check(names == [p.name for p in original] and len(names) == len(set(names)), "Total validation list")
    combined_manifest = manifest(mv.MERGED)
    total_manifest = manifest(root)
    combined_val = {mv.MERGED / r["image"]: r["sha256"] for r in combined_manifest if r["split"] == "val"}
    total_val = {root / r["image"]: r["sha256"] for r in total_manifest if r["split"] == "val"}
    val_hashes = {total_val[p] for p in actual}
    mv.check(len(val_hashes) == len(actual), "Repeated images in Total val")
    train_hashes = {r["sha256"] for r in combined_manifest + total_manifest if r["split"] == "train"}

    def verify(item):
        old, new = item
        expected = total_val[new]
        mv.check(combined_val[old] == expected == mv.sha(new)
                 and (old.samefile(new) or mv.sha(old) == expected), new)
        old_label = mv.MERGED / "labels/val" / (old.stem + ".txt")
        new_label = root / "labels/val" / (new.stem + ".txt")
        mv.check(old_label.read_bytes() == new_label.read_bytes(), new_label)

    sizes = {p.stat().st_size for p in actual}
    baseline_cfg = yaml.safe_load(vv.DATA_YAML.read_bytes())
    baseline_train = (vv.DATA / baseline_cfg["train"]).read_text(encoding="utf-8").splitlines()
    skipped = set(mv.read(vv.BASELINE / "loader_report.json")["splits"]["train"]["excluded_images"])
    candidates = [p for p in map(Path, baseline_train)
                  if p.name not in skipped and p.stat().st_size in sizes]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(verify, zip(original, actual, strict=True)))
        train_hashes.update(pool.map(mv.sha, candidates))
    mv.check(not val_hashes.intersection(train_hashes), "Training image in Total validation")
    return path, sorted(names)
