"""Build a new YOLO dataset from the merged dataset and four annotation CSVs."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import yaml
from PIL import Image


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
BASE = DATASETS / "vehide_merged_yolo"
SOURCES = {
    "analytics_vidya": "analytics_vidya",
    "data1a": "data1a",
    "coco_damage": "Coco Car Damage Detection Dataset",
    "autoru": "autoru",
}
CLASSES = [
    ("mat_bo_phan", "Отсутствующая деталь", ("missing_part",)),
    ("rach", "Разрыв материала", ("tear",)),
    ("mop_lom", "Вмятина", ("dent",)),
    ("tray_son", "Царапина, повреждение краски", ("scratch",)),
    ("vo_kinh", "Разбитое стекло", ("glass_shatter",)),
    ("thung", "Отверстие, пробоина", ("hole",)),
    ("be_den", "Сломанная фара или деталь", ("broken_part", "lamp_broken")),
    ("crack", "Трещина", ("crack",)),
    ("peeling", "Отслаивание покрытия", ("peeling",)),
    ("paint_chip", "Скол краски", ("paint_chip",)),
    ("corrosion", "Коррозия", ("corrosion",)),
    ("tire_flat", "Повреждение шины", ("tire_flat",)),
]
CLASS_IDS = {alias: i for i, (_, _, aliases) in enumerate(CLASSES) for alias in aliases}
SPLITS = ("train", "val", "test")
FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
HOLDOUT_METADATA = {".csv", ".txt", ".json", ".md"}
JPEG_EOI = b"\xff\xd9"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Photo:
    path: Path
    source: str
    original_split: str
    split: str
    relative_image: Path
    labels: list[str]
    rows: list[dict] = field(default_factory=list)
    base_sha: str = ""
    base_boxes: int = 0
    image_sha: str = ""
    append_jpeg_eoi: bool = False
    pixel_sha: str = ""
    size: tuple = ()
    thumb: np.ndarray | None = None
    new_labels: list[str] = field(default_factory=list)
    annotation: str = ""

    @property
    def label_path(self):
        return Path("labels", *self.relative_image.parts[1:]).with_suffix(".txt")


def bounds(box, tolerance=1e-9):
    x, y, w, h = box
    return (all(map(math.isfinite, box)) and 0 < w <= 1 and 0 < h <= 1
            and x - w/2 >= -tolerance and x + w/2 <= 1 + tolerance
            and y - h/2 >= -tolerance and y + h/2 <= 1 + tolerance)


def convert(row, size):
    width, height = size
    normalized = tuple(float(row[k]) for k in ("x_center", "y_center", "width", "height"))
    check(bounds(normalized, 1e-6), row)
    if "bbox_x1" in row:
        x1, y1, x2, y2 = [float(row[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
        check(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, row)
        box = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
        check(all(abs(a-b) <= 1e-6 for a, b in zip(normalized, box)), row)
    else:
        box = normalized
    check(bounds(box), row)
    return f"{CLASS_IDS[row['class_name']]} " + " ".join(f"{value:.12f}" for value in box)


def load_base():
    config = yaml.safe_load((BASE / "data.yaml").read_bytes())
    check(config["names"] == {i: row[0] for i, row in enumerate(CLASSES[:7])}, config)
    photos = []
    for row in csv_rows(BASE / "audit/manifest.csv"):
        relative = Path(row["image"])
        split = row["split"]
        check(relative.parts[:2] == ("images", split) and split in SPLITS, row)
        photo = Photo(BASE / relative, row["source"], row["original_split"], split, relative, [],
                      base_sha=row["sha256"], base_boxes=int(row["boxes"]),
                      size=(int(row["width"]), int(row["height"])),
                      annotation=row["annotation"])
        photos.append(photo)
    for split in SPLITS:
        for prefix, expected in [
            ("images", {p.relative_image for p in photos if p.split == split}),
            ("labels", {p.label_path for p in photos if p.split == split}),
        ]:
            actual = {p.relative_to(BASE) for p in (BASE / prefix / split).rglob("*") if p.is_file()}
            extras = actual - expected
            check(expected <= actual and all(
                prefix == "images" and split != "train" and p.suffix.lower() in HOLDOUT_METADATA
                for p in extras
            ), f"Base {prefix}/{split} differs from the manifest")
    return photos


def load_new():
    photos = []
    for source, folder in SOURCES.items():
        root = DATASETS / folder
        groups = defaultdict(list)
        for row in csv_rows(root / "annotations.csv"):
            relative = Path(row["image_path"])
            check(not relative.is_absolute() and ".." not in relative.parts, row)
            groups[relative].append(row)
        for i, (relative, rows) in enumerate(sorted(groups.items()), start=1):
            splits = {r.get("split") or "reviewed" for r in rows}
            states = {r["status"] for r in rows}
            check(len(splits) == 1 and states in ({"annotated"}, {"no_damage"}), relative)
            name = Path("images", "train", f"{source}_{i:06d}{relative.suffix.lower()}")
            photos.append(Photo(root / relative, source, splits.pop(), "train", name, [], rows=rows,
                                annotation=(root / "annotations.csv").relative_to(DATASETS).as_posix()))
    return photos


def inspect(photo):
    raw = photo.path.read_bytes()
    if not photo.base_sha and raw.startswith(b"\xff\xd8") and not raw.endswith(JPEG_EOI):
        photo.append_jpeg_eoi = True
        raw += JPEG_EOI
    photo.image_sha = digest(raw)
    if photo.base_sha:
        check(photo.image_sha == photo.base_sha, photo.path)
        photo.labels = (BASE / photo.label_path).read_text(encoding="ascii").splitlines()
        check(len(photo.labels) == photo.base_boxes, photo.label_path)
        if photo.split == "train":
            return photo
    with Image.open(io.BytesIO(raw)) as im:
        check(im.format in FORMATS and im.getexif().get(274, 1) in (0, 1), photo.path)
        check(min(im.size) >= 10, photo.path)
        if im.format == "JPEG":
            check(raw.endswith(JPEG_EOI), f"Missing JPEG EOI: {photo.path}")
        if photo.base_sha:
            check(im.size == photo.size, photo.path)
        else:
            photo.relative_image = photo.relative_image.with_suffix(FORMATS[im.format])
            photo.size = im.size
        rgb = im.convert("RGB")
        photo.pixel_sha = digest(str(im.size).encode("ascii") + rgb.tobytes())
        photo.thumb = cv2.resize(np.asarray(rgb), (32, 32), interpolation=cv2.INTER_AREA)
    for row in photo.rows:
        check(photo.size == (int(row["image_width"]), int(row["image_height"])), row)
        if row["status"] == "annotated":
            photo.labels.append(convert(row, photo.size))
        else:
            check(not any(row[k] for k in ("class_name", "x_center", "y_center", "width", "height")), row)
    return photo


def fingerprints(photos, mirror=False):
    coeffs = []
    for photo in photos:
        thumbnail = photo.thumb[:, ::-1] if mirror else photo.thumb
        gray = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY).astype(np.float32)
        coeffs.append(cv2.dct(gray)[:16, :16].ravel())
    coeffs = np.stack(coeffs)
    return np.packbits(coeffs > np.median(coeffs, axis=1, keepdims=True), axis=1)


def near_holdout(new, protected):
    """Screen for rescaled, recompressed and mirrored variants of the same frame."""
    ref = fingerprints(protected)
    found = {}
    for mirror in (False, True):
        query = fingerprints(new, mirror)
        for first in range(0, len(query), 512):
            distances, indices = cv2.batchDistance(
                query[first:first+512], ref, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=8
            )
            for i, k in np.argwhere(distances <= 72):
                j = first + i
                photo, other = new[j], protected[indices[i, k]]
                w, h = photo.size
                rw, rh = other.size
                if not 0.98 <= w*rh/(h*rw) <= 1.02:
                    continue
                thumbnail = photo.thumb[:, ::-1] if mirror else photo.thumb
                error = float(np.abs(thumbnail.astype(np.int16) - other.thumb).mean())
                if error <= 4 and (j not in found or error < found[j][2]):
                    found[j] = (other, "mirrored_holdout" if mirror else "similar_holdout", error)
    return found


def label_key(line):
    cls, *box = line.split()
    return int(cls), *(round(float(v), 8) for v in box)


def select(base, new):
    protected = [p for p in base if p.split != "train"]
    holdout_hashes = {p.image_sha: p for p in protected}
    holdout_pixels = {p.pixel_sha: p for p in protected}
    train_hashes = {p.image_sha: p for p in base if p.split == "train"}
    train_pixels = {}
    near = near_holdout(new, protected)
    selected, blocked, imports = [], [], []
    for i, photo in enumerate(new):
        target = holdout_hashes.get(photo.image_sha) or holdout_pixels.get(photo.pixel_sha)
        reason = "exact_holdout" if target else ""
        error = None
        if target is None and i in near:
            target, reason, error = near[i]
        boxes_added = 0
        archive = ""
        if target is not None:
            archive = Path("excluded_from_train", *photo.relative_image.parts).as_posix()
            blocked.append((photo, Path(archive)))
        else:
            target = train_hashes.get(photo.image_sha) or train_pixels.get(photo.pixel_sha)
            if target is None:
                target, reason = photo, "new_train"
                selected.append(photo)
            else:
                reason = "shared_train_photo"
            used = {label_key(line) for line in target.labels + target.new_labels}
            if target is photo:
                boxes_added = len(photo.labels)
            else:
                for line in photo.labels:
                    key = label_key(line)
                    if key not in used:
                        target.new_labels.append(line)
                        used.add(key)
                        boxes_added += 1
            train_hashes[photo.image_sha] = target
            train_pixels[photo.pixel_sha] = target
        imports.append(dict(
            source=photo.source, source_image=photo.path.relative_to(DATASETS).as_posix(),
            original_split=photo.original_split, result=reason, target=target.relative_image.as_posix(),
            boxes_in=len(photo.labels), boxes_added=boxes_added, archive=archive, mean_rgb_error=error,
            appended_jpeg_eoi=photo.append_jpeg_eoi,
        ))
    return selected, blocked, imports


def copy_image(path, out, expected_sha=None, append_jpeg_eoi=False):
    content = path.read_bytes()
    if append_jpeg_eoi:
        content += JPEG_EOI
    identity = digest(content)
    check(expected_sha in (None, identity), path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        stream.write(content)
    check(digest(out.read_bytes()) == identity, out)
    return identity


def publish_photo(photo, stage):
    image_out = stage / photo.relative_image
    copy_image(photo.path, image_out, photo.image_sha, photo.append_jpeg_eoi)
    label_out = stage / photo.label_path
    label_out.parent.mkdir(parents=True, exist_ok=True)
    lines = photo.labels + photo.new_labels
    if photo.base_sha and not photo.new_labels:
        label_in = BASE / photo.label_path
        data = label_in.read_bytes()
        check(data.decode("ascii").splitlines() == lines, label_in)
    else:
        data = "".join(f"{line}\n" for line in lines).encode("ascii")
    with label_out.open("xb") as stream:
        stream.write(data)
    check(label_out.read_bytes() == data, label_out)
    classes = set()
    for line in data.decode("ascii").splitlines():
        cls, *box = line.split()
        cls = int(cls)
        check(0 <= cls < len(CLASSES) and bounds(tuple(map(float, box)), 1e-6), line)
        classes.add(cls)
    return dict(image=photo.relative_image.as_posix(), source=photo.source,
                src_image=photo.path.relative_to(DATASETS).as_posix(), annotation=photo.annotation,
                original_split=photo.original_split, split=photo.split, width=photo.size[0],
                height=photo.size[1], sha256=photo.image_sha, label_sha256=digest(data),
                boxes=len(lines), classes=" ".join(map(str, sorted(classes))))


def archive_photo(task, stage):
    photo, relative = task
    copy_image(photo.path, stage / relative, photo.image_sha, photo.append_jpeg_eoi)
    label = Path(relative.parts[0], "labels", *relative.parts[2:]).with_suffix(".txt")
    (stage / label).parent.mkdir(parents=True, exist_ok=True)
    with (stage / label).open("x", encoding="ascii", newline="\n") as output:
        output.writelines(f"{line}\n" for line in photo.labels)


def copy_unlabeled(new, stage, pool):
    reviewed = {p.path for p in new}
    paths = []
    for source, folder in SOURCES.items():
        root = DATASETS / folder
        # Auto.ru also keeps checkpoint backups and a derived gallery of damaged photos.
        scan = root / "images" if source == "autoru" else root
        for path in sorted(scan.rglob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path not in reviewed:
                paths.append((path, Path("unlabeled", source, path.relative_to(root))))

    def copy(task):
        path, relative = task
        sha = copy_image(path, stage / relative)
        return dict(source_image=path.relative_to(DATASETS).as_posix(),
                    copy=relative.as_posix(), sha256=sha)

    return list(pool.map(copy, paths))


def copy_holdout_metadata(base, stage, pool):
    expected = {p.relative_image for p in base if p.split != "train"}
    paths = [p.relative_to(BASE) for split in ("val", "test")
             for p in (BASE / "images" / split).rglob("*")
             if p.is_file() and p.relative_to(BASE) not in expected]
    paths.extend(Path(name) for name in ("annotations.csv", "annotations_progress.json")
                 if (BASE / name).is_file())
    list(pool.map(lambda path: copy_image(BASE / path, stage / path), paths))


def report(stage, manifest, imports, unlabeled, base):
    by_split = {}
    for split in SPLITS:
        rows = [r for r in manifest if r["split"] == split]
        by_split[split] = {
            "images": len(rows), "boxes": sum(r["boxes"] for r in rows),
            "no_damage": sum(r["boxes"] == 0 for r in rows),
        }
        if split != "train":
            check(len(rows) == sum(p.split == split for p in base), split)
    by_source = {}
    for source in SOURCES:
        rows = [r for r in imports if r["source"] == source]
        by_source[source] = {
            "reviewed": len(rows), "input_boxes": sum(r["boxes_in"] for r in rows),
            "added_images": sum(r["result"] == "new_train" for r in rows),
            "added_boxes": sum(r["boxes_added"] for r in rows),
            "archived_holdout_images": sum(bool(r["archive"]) for r in rows),
            "archived_holdout_boxes": sum(r["boxes_in"] for r in rows if r["archive"]),
            "merged_train_duplicates": sum(r["result"] == "shared_train_photo" for r in rows),
        }
    check(by_split["train"]["boxes"] == sum(len(p.labels) for p in base if p.split == "train")
          + sum(r["added_boxes"] for r in by_source.values()), "Training box counts do not reconcile")
    check(len(manifest) == len({r["sha256"] for r in manifest}), "Repeated training or evaluation photo")
    train_classes = Counter(int(c) for r in manifest if r["split"] == "train" for c in r["classes"].split())
    summary = dict(splits=by_split, sources=by_source, unlabeled_images=len(unlabeled),
                   validation_and_test_byte_identical=True,
                   classes=[dict(id=i, name=name, ru=ru, train_images=train_classes[i])
                            for i, (name, ru, _) in enumerate(CLASSES)])
    (stage / "audit/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASETS / "total")
    args = parser.parse_args()
    out = args.output.resolve()
    check(out.parent.is_dir() and not out.exists(), f"Output already exists or invalid parent: {out}")
    stage = out.with_name(f".{out.name}-building-{uuid4().hex[:8]}")
    cv2.setNumThreads(1)
    base, new = load_base(), load_new()
    print(f"Verifying {len(base)} base and {len(new)} newly reviewed photos", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        base = list(pool.map(inspect, base))
        new = list(pool.map(inspect, new))
        print("Checking exact and visually similar holdout copies", flush=True)
        selected, blocked, imports = select(base, new)
        (stage / "audit").mkdir(parents=True)
        print(f"Copying {len(base)+len(selected)} YOLO images and {len(blocked)} archived copies", flush=True)
        manifest = list(pool.map(lambda photo: publish_photo(photo, stage), base + selected))
        list(pool.map(lambda task: archive_photo(task, stage), blocked))
        copy_holdout_metadata(base, stage, pool)
        unlabeled = copy_unlabeled(new, stage, pool)
    write_csv(stage / "audit/manifest.csv", manifest)
    write_csv(stage / "audit/imports.csv", imports)
    if unlabeled:
        write_csv(stage / "audit/unlabeled.csv", unlabeled)
    config = {split: f"images/{split}" for split in SPLITS}
    config.update(nc=len(CLASSES), names={i: row[0] for i, row in enumerate(CLASSES)})
    (stage / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    summary = report(stage, manifest, imports, unlabeled, base)
    os.rename(stage, out)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
