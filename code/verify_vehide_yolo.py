"""Read back the YOLO files and compare them to the original annotation geometries."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")

import ultralytics
from ultralytics.data.utils import check_det_dataset, verify_image_label


# Independent reference, in the order used in the original VehiDE project.
EXPECTED = ["mat_bo_phan", "rach", "mop_lom", "tray_son", "vo_kinh", "thung", "be_den"]
CARDD = {"dent": 2, "scratch": 3, "lamp broken": 6, "glass shatter": 4}
CPD = {"Missing part": 0, "Dent": 2, "Scratch": 3, "Broken part": 6}
SPLITS = ("train", "val", "test")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def corners(cls, points, w, h):
    norm = np.clip(np.asarray(points, dtype=float) / [w, h], 0, 1)
    return [cls, *norm.min(axis=0), *norm.max(axis=0)]


def originals():
    all_records = {}
    for split, name in (("image", "0Train_via_annos.json"), ("validation", "0Val_via_annos.json")):
        for image, record in read(DATA / "vehide" / name).items():
            all_records[f"vehide/{split}/{split}/{image}"] = record["regions"]
    for split in SPLITS:
        coco = read(DATA / "cardd" / f"{split}.json")
        ids = {obj["id"]: obj["name"] for obj in coco["categories"]}
        images = {obj["id"]: obj for obj in coco["images"]}
        for obj in images.values():
            all_records[f"cardd/{split}/{obj['file_name']}"] = []
        for obj in coco["annotations"]:
            cls = ids[obj["category_id"]]
            if cls in CARDD:
                im = images[obj["image_id"]]
                pts = np.concatenate(obj["segmentation"]).reshape(-1, 2)
                box = corners(CARDD[cls], pts, im["width"], im["height"])
                all_records[f"cardd/{split}/{im['file_name']}"].append(box)
    return all_records


def expected(row, source, width, height):
    name = row["src_image"]
    if row["source"] == "vehide":
        check(name.startswith("vehide/"), name)
        boxes = [corners(EXPECTED.index(r["class"]), list(zip(r["all_x"], r["all_y"])), width, height)
                 for r in source[name]]
    elif row["source"] == "cardd":
        check(name.startswith("cardd/"), name)
        boxes = source[name]
    else:
        path = DATA / row["annotation"]
        check(name.startswith("car dent/") and row["source"] == "cpd", name)
        check(Path(name).name.split(".rf.")[0] == path.stem.replace(" ", "-").replace(".", "_"), name)
        doc = read(path)
        boxes = [corners(CPD[r["classTitle"]], r["points"]["exterior"],
                         doc["size"]["width"], doc["size"]["height"])
                 for r in doc["objects"] if r["classTitle"] in CPD]
    return np.array([b for b in boxes if b[3] > b[1] and b[4] > b[2]])


def verify(row, folder, source):
    image = folder / row["image"]
    label = folder / "labels" / row["split"] / (image.stem + ".txt")
    orig = DATA / row["src_image"]
    check(not image.samefile(orig) and image.parent.name == row["split"], image)
    check(hashlib.sha256(image.read_bytes()).hexdigest() == row["sha256"]
          == hashlib.sha256(orig.read_bytes()).hexdigest(), image)
    args = (str(image), str(label), "", False, len(EXPECTED), 0, 0, False)
    path, loaded, shape, seg, _, missing, found, empty, corrupt, msg = verify_image_label(args)
    check(path and not msg and not seg and (missing, found, empty, corrupt) == (0, 1, 0, 0), (image, msg))
    h, w = shape
    check((w, h) == (int(row["width"]), int(row["height"])), image)
    lines = [s.split() for s in label.read_text(encoding="ascii").splitlines()]
    check(len(lines) == len(loaded) == int(row["boxes"]), label)
    check(all(len(t) == 5 and t[0] in "0123456" and len(t[0]) == 1 for t in lines), label)
    yolo = np.array(lines, dtype=float)
    check(np.array_equal(loaded, yolo.astype("float32")), label)
    ids, x, y, dx, dy = yolo.T
    check((dx > 0).all() and (dy > 0).all() and (yolo[:, 1:] <= 1).all(), label)
    xyxy = np.column_stack([ids, x-dx/2, y-dy/2, x+dx/2, y+dy/2])
    check((xyxy[:, 1:] >= -1e-12).all() and (xyxy[:, 1:] <= 1+1e-12).all(), label)
    ref = expected(row, source, w, h)
    check(xyxy.shape == ref.shape and np.array_equal(ids, ref[:, 0]), label)
    delta = np.max(np.abs(xyxy[:, 1:] - ref[:, 1:]) * [w, h, w, h])
    check(delta < 1e-5, (label, delta))
    result = ids.astype(int).tolist()
    check(sorted(set(result)) == list(map(int, row["classes"].split())), label)
    return result, float(delta)


def verify_manifest(folder, rows, source, audit):
    check(len({r["sha256"] for r in rows}) == len(rows) == len({r["src_image"] for r in rows}),
          "Duplicate photo")
    images = {folder / r["image"] for r in rows}
    labels = {folder / "labels" / p.parent.name / (p.stem + ".txt") for p in images}
    check(len(labels) == len(images) == len(rows), "Overlapping names")
    for kind, paths in (("images", images), ("labels", labels)):
        actual = {p for p in (folder / kind).glob("*/*") if p.is_file()}
        check(actual == paths, (kind, list(actual ^ paths)[:5]))
    excluded = read(audit / "exclusions.json")
    kept = {r["src_image"]: r["split"] for r in rows}
    skipped = {r["image"]: r for r in excluded if r["reason"] not in ("zero_area", "duplicate_box")}
    dent = {p.relative_to(DATA).as_posix() for p in (DATA / "car dent").glob("*/images/*.jpg")}
    check(not skipped.keys() & kept.keys() and skipped.keys() | kept.keys() == dent | source.keys(),
          "Unaccounted source image")
    for name, records in source.items():
        if name.startswith("cardd/"):
            check(bool(records) == (name in kept), name)
    matches = read_csv(audit / "cpd_matches.csv")
    check({r["source"] for r in matches} ==
          {p.relative_to(DATA).as_posix() for p in
           (DATA / "car-parts-and-damage-dataset/Car parts dataset/File1/ann").glob("*.json")},
          "Unaccounted CPD annotations")
    for r in matches:
        if r["photo"] not in kept:
            check(not any(obj["classTitle"] in CPD for obj in read(DATA / r["source"])["objects"]), r)
    for row in skipped.values():
        if row["reason"] == "duplicate_photo":
            kept[row["image"]] = kept[row["kept"]]
    pairs = read_csv(audit / "similar_pairs.csv")
    for pair in pairs:
        check(kept[pair["a"]] == kept[pair["b"]], pair)
    return len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DATA / "vehide_merged_yolo")
    folder = parser.parse_args().folder.resolve()
    audit = folder / "audit"
    config = check_det_dataset(str(folder / "data.yaml"), autodownload=False)
    check(config["nc"] == len(EXPECTED) and config["names"] == dict(enumerate(EXPECTED)), config)
    for split in SPLITS:
        check(Path(config[split]) == folder / "images" / split, config)
    rows = read_csv(audit / "manifest.csv")
    source = originals()
    n_pairs = verify_manifest(folder, rows, source, audit)
    report = read(audit / "summary.json")
    photo_counts, box_counts, counts = defaultdict(Counter), defaultdict(Counter), Counter()
    max_delta = 0
    print(f"Validating {len(rows)} pairs with Ultralytics {ultralytics.__version__}", flush=True)
    with ThreadPoolExecutor(8) as pool:
        for index, (r, (ids, delta)) in enumerate(zip(rows, pool.map(lambda r: verify(r, folder, source), rows)), 1):
            max_delta = max(delta, max_delta)
            for key in ["all", r["source"], r["split"]] + (["added"] if r["source"] != "vehide" else []):
                photo_counts[key].update(set(ids))
                box_counts[key].update(ids)
                counts[key] += 1
            if index % 4000 == 0:
                print(index, "checked", flush=True)
    expected_stats = {k: report[k] for k in ("all", "added")} | report["source"] | report["split"]
    for key, ref in expected_stats.items():
        computed = dict(images=counts[key], boxes=box_counts[key].total(),
                        images_by_class=[photo_counts[key][i] for i in range(7)],
                        boxes_by_class=[box_counts[key][i] for i in range(7)])
        check(computed == ref, (key, computed, ref))
    result = dict(status="passed", ultralytics=ultralytics.__version__, checked_images=counts["all"],
                  checked_boxes=box_counts["all"].total(), max_corner_error_pixels=max_delta,
                  checked_similar_pairs=n_pairs, byte_identical_to_sources=True,
                  same_file_as_source=0, repeated_sha256=0, missing_labels=0, empty_labels=0,
                  loader_warnings=0, class_mismatches=0, related_pairs_across_splits=0)
    (audit / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
