"""Build a local YOLO detection dataset from VehiDE, CarDD and CPD/car dent.

Run in .venv-yolo. The output must be a new directory. Sources are read only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageFile

DATA = Path(__file__).resolve().parents[1] / "datasets"
OUT = DATA / "vehide_merged_yolo"
CPD = DATA / "car-parts-and-damage-dataset"
DENT = DATA / "car dent"
NAMES = ("mat_bo_phan", "rach", "mop_lom", "tray_son", "vo_kinh", "thung", "be_den")
RU = ("Отсутствующая деталь", "Разрыв материала", "Вмятина", "Царапина, повреждение краски",
      "Разбитое стекло", "Отверстие, пробоина", "Сломанная фара или деталь")
CARDD_MAP = {"dent": 2, "scratch": 3, "glass shatter": 4, "lamp broken": 6,
             "crack": None, "tire flat": None}
CPD_MAP = {"Dent": 2, "Scratch": 3, "Broken part": 6, "Missing part": 0,
           "Flaking": None, "Paint chip": None, "Cracked": None, "Corrosion": None}
SPLITS = ("train", "val", "test")
VEHIDE_DIRS = {"train": ("image/image", "0Train_via_annos.json"),
               "val": ("validation/validation", "0Val_via_annos.json")}
SOURCES = ("vehide", "cardd", "cpd")
WORKERS = 8


def require(ok, details):
    if not ok:
        raise ValueError(details)


def read_json(path):
    return json.loads(path.read_bytes())


def rel(path):
    return path.relative_to(DATA).as_posix()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass
class Photo:
    path: Path
    w: int
    h: int
    fmt: str
    sha: str
    thumb: np.ndarray | None
    problem: str = ""
    source: str = ""
    split: str = ""
    original_split: str = ""
    annotation: str = ""
    labels: list[str] = field(default_factory=list)

    @property
    def classes(self):
        return {int(row.split()[0]) for row in self.labels}

    @property
    def stem(self):
        name = self.path.stem.split(".rf.")[0] if self.source == "cpd" else self.path.stem
        return f"{self.source}_{name}"

    @property
    def filename(self):
        return self.stem + (".png" if self.fmt == "PNG" else ".jpg")


def inspect(path):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        require(im.format in {"JPEG", "PNG"} and im.getexif().get(274, 1) in (0, 1), path)
        p = Photo(path, *im.size, im.format, hashlib.sha256(raw).hexdigest(), None)
        try:
            im.load()
        except OSError as exc:
            p.problem = f"decode: {exc}"
        if not p.problem and im.format == "JPEG" and not raw.endswith(b"\xff\xd9"):
            p.problem = "JPEG: missing final EOI or damaged trailer"
        if not p.problem:
            p.thumb = cv2.resize(np.asarray(im.convert("RGB")), (32, 32), interpolation=cv2.INTER_AREA)
    return p


def bounds(xs, ys):
    require(len(xs) == len(ys) >= 3 and all(map(math.isfinite, (*xs, *ys))), "Invalid polygon")
    return min(xs), min(ys), max(xs), max(ys)


class Conversion:
    def __init__(self, photos):
        self.photos = photos
        self.events = []
        self.links = []
        self.pairs = []
        self.ignored = Counter()
        self.clipped = Counter()
        self.raw_classes = Counter()
        self.checked_vehide = 0
        self.checked_cardd = 0

    def start(self, path, source, split, annotation):
        p = self.photos[path]
        require(not p.source and split in SPLITS, path)
        p.source = source
        p.original_split = p.split = split
        p.annotation = rel(annotation)
        return p

    def add(self, p, cls, name, corners, dims, idx):
        self.raw_classes[f"{p.source}/{name}"] += 1
        if cls is None:
            self.ignored[f"{p.source}/{name}"] += 1
            return
        w, h = dims
        require(w > 0 and h > 0 and all(map(math.isfinite, corners)), p.path)
        clipped = tuple(min(max(0, x), lim) for x, lim in zip(corners, (w, h, w, h)))
        if clipped != corners:
            self.clipped[p.source] += 1
        # Quantize endpoints first to keep boxes on image boundaries consistent.
        scale = 10**10
        x1, y1, x2, y2 = [round(x * scale / lim) for x, lim in zip(clipped, (w, h, w, h))]
        if x1 >= x2 or y1 >= y2:
            self.events.append(dict(reason="zero_area", image=rel(p.path), region=idx, cls=name))
            return
        values = ((x1+x2)/(2*scale), (y1+y2)/(2*scale), (x2-x1)/scale, (y2-y1)/scale)
        line = str(cls) + " " + " ".join(f"{x:.11f}" for x in values)
        if line in p.labels:
            self.events.append(dict(reason="duplicate_box", image=rel(p.path), region=idx, cls=name))
        else:
            p.labels.append(line)

    def vehide(self):
        root = DATA / "vehide"
        existing = root / "yolo_detection"
        schema = yaml.safe_load((existing / "vehide.yaml").read_bytes())
        require(schema["nc"] == 7 and schema["names"] == dict(enumerate(NAMES)), schema)
        for split, (folder, filename) in VEHIDE_DIRS.items():
            path = root / filename
            records = read_json(path)
            require(set(records) == {f.name for f in (root / folder).glob("*.jpg")}, path)
            for key, record in records.items():
                require(key == record["name"], key)
                p = self.start(root / folder / key, "vehide", split, path)
                for i, region in enumerate(record["regions"]):
                    name = region["class"]
                    self.add(p, NAMES.index(name), name, bounds(region["all_x"], region["all_y"]),
                             (p.w, p.h), i)
                old = (existing / "labels" / split / (p.path.stem + ".txt")).read_text().splitlines()
                require(len(old) == len(p.labels) > 0, p.path)
                for a, b in zip(old, p.labels):
                    require(len(a.split()) == 5 and all(abs(float(x)-float(y)) < 5.1e-9
                            for x, y in zip(a.split(), b.split())), (p.path, a, b))
                    self.checked_vehide += 1

    def cardd(self):
        root = DATA / "cardd"
        for split in SPLITS:
            path = root / f"{split}.json"
            doc = read_json(path)
            names = {r["id"]: r["name"] for r in doc["categories"]}
            require(len(names) == len(CARDD_MAP) and set(names.values()) == CARDD_MAP.keys(), names)
            images = {}
            for row in doc["images"]:
                p = self.start(root / split / row["file_name"], "cardd", split, path)
                require((p.w, p.h) == (row["width"], row["height"]) and row["id"] not in images, p.path)
                images[row["id"]] = p
            require(len(images) == len(list((root / split).glob("*.jpg"))), path)
            for obj in doc["annotations"]:
                p = images[obj["image_id"]]
                name = names[obj["category_id"]]
                x, y, w, h = obj["bbox"]
                box = (x, y, x+w, y+h)
                xy = [n for contour in obj["segmentation"] for n in contour]
                actual = bounds(xy[::2], xy[1::2])
                require(not obj["iscrowd"] and max(abs(i-j) for i, j in zip(box, actual)) < 1e-6,
                        (p.path, obj["id"]))
                self.checked_cardd += 1
                self.add(p, CARDD_MAP[name], name, box, (p.w, p.h), obj["id"])

    def cpd(self):
        # The two local folder names are reversed. Check the class tables, not their names.
        damage_root = CPD / "Car parts dataset"
        part_root = CPD / "Car damages dataset"
        meta = {r["id"]: r["title"] for r in read_json(damage_root / "meta.json")["classes"]}
        parts = {r["title"] for r in read_json(part_root / "meta.json")["classes"]}
        names = yaml.safe_load((DENT / "data.yaml").read_bytes())["names"]
        require(set(meta.values()) == CPD_MAP.keys() and set(names) == (parts | CPD_MAP.keys()), names)
        damage = cpd_index(damage_root)
        bodies = cpd_index(part_root)
        check_pointers(damage, bodies)
        groups = defaultdict(list)
        for path, p in self.photos.items():
            if path.is_relative_to(DENT):
                groups[path.name.split(".rf.")[0]].append(p)
                require(p.thumb is not None and (p.w, p.h) == (432, 432), path)
        require(groups.keys() == (damage.keys() | bodies.keys()), "Unpaired CPD/car dent names")
        for key, group in groups.items():
            # All damage labels of the Roboflow export must be accounted for in CPD.
            refs = {p.path: dent_vertices(p, names) for p in group}
            has_parts = key in bodies
            allowed = parts if has_parts else CPD_MAP.keys()
            require(all(cl in allowed for points in refs.values() for cl, _, _ in points), key)
            if key not in damage:
                for p in group:
                    self.events.append(dict(reason="body_parts_only", image=rel(p.path)))
                continue
            record = read_json(damage[key])
            ref = read_json(bodies[key]) if has_parts else record
            require(record["size"] == ref["size"], key)
            w, h = (record["size"][dim] for dim in ("width", "height"))
            clean, error = clean_photo(group, key)
            # For three-file groups Roboflow wrote the unscaled body coordinates
            # beside the two collage files. Their left side identifies the clean image.
            check = [p for p in group if p is not clean] if len(group) == 3 else [clean]
            points = {(o["classTitle"], round(x/w, 7), round(y/h, 7))
                      for o in ref["objects"] for x, y in o["points"]["exterior"]}
            agreement = min(len(points & refs[p.path]) / len(points) for p in check)
            require(agreement >= .90, (key, agreement))
            for other in group:
                if other is not clean:
                    self.events.append(dict(reason="mask_collage", image=rel(other.path), clean=rel(clean.path)))
            self.links.append(dict(key=key, photo=rel(clean.path), source=rel(damage[key]),
                                   count=len(group), part_reference=has_parts, pixel_mae=error,
                                   vertex_agreement=agreement))
            split = clean.path.parents[1].name
            p = self.start(clean.path, "cpd", "val" if split == "valid" else split, damage[key])
            for obj in record["objects"]:
                name = obj["classTitle"]
                require(obj["geometryType"] == "polygon" and meta[obj["classId"]] == name, key)
                box = bounds(*zip(*obj["points"]["exterior"]))
                self.add(p, CPD_MAP[name], name, box, (w, h), obj["id"])
        require(len(self.links) == len(damage), "Unpaired damage polygons")


def cpd_index(root):
    return {p.stem.replace(" ", "-").replace(".", "_"): p
            for p in sorted((root / "File1/ann").glob("*.json"))}


def check_pointers(damage, bodies):
    # Inspect local Git metadata without checking out or fetching LFS objects.
    tree = subprocess.check_output(["git", "-c", f"safe.directory={CPD.as_posix()}", "-C", str(CPD),
                                    "ls-tree", "-r", "HEAD"]).decode("utf-8")
    blobs = {name: info.split()[-1] for info, name in
             (line.split("\t", 1) for line in tree.splitlines() if "/File1/img/" in line)}

    def blob(ann):
        return blobs[(ann.parent.parent / "img" / ann.stem).relative_to(CPD).as_posix()]

    for key in damage.keys() & bodies.keys():
        require(blob(damage[key]) == blob(bodies[key]), f"CPD images differ for {key}")


def dent_vertices(p, names):
    txt = p.path.parents[1] / "labels" / (p.path.stem + ".txt")
    points = set()
    for line in txt.read_text().splitlines():
        code, *xy = line.split()
        require(0 <= int(code) < len(names) and len(xy) >= 6 and len(xy) % 2 == 0, txt)
        require(all(0 <= float(x) <= 1 for x in xy), txt)
        points.update((names[int(code)], round(float(x), 7), round(float(y), 7))
                      for x, y in zip(xy[::2], xy[1::2]))
    require(points, txt)
    return points


def clean_photo(group, key):
    if len(group) == 1:
        require(key.endswith(("_jpg", "_jpeg")), key)
        return group[0], None
    require(len(group) in (2, 3) and key.endswith("_png"), key)
    # A correct frame matches the unpainted left half of every other variant.
    # Ignore the column near the central seam.
    scores = []
    for i, p in enumerate(group):
        reduced = p.thumb.reshape(32, 16, 2, 3).mean(2)
        mae = max(abs(reduced[:, :15] - q.thumb[:, :15]).mean() for q in group if q is not p)
        scores.append((float(mae), i))
    (best, idx), (next_best, _), *_ = sorted(scores)
    require(best < 2 and next_best - best > 10, (key, scores))
    return group[idx], best


def candidates(photos):
    """Perceptual hash only generates candidates. Never remove a photo on hash alone."""
    gray = np.array([cv2.cvtColor(p.thumb, cv2.COLOR_RGB2GRAY) for p in photos])
    pairs = set()
    for n, limit in ((16, 82), (10, 20)):
        def hashes(images):
            dct = np.array([cv2.dct(np.float32(x))[:n, :n].flatten() for x in images])
            return np.packbits(dct > np.median(dct, axis=1, keepdims=True), axis=1)

        ref = hashes(gray)
        for flip, query in enumerate((ref, hashes(gray[:, :, ::-1]))):
            for first in range(0, len(query), 1024):
                distance, indices = cv2.batchDistance(query[first:first+1024], ref, cv2.CV_32S,
                                                      normType=cv2.NORM_HAMMING, K=min(10, len(ref)))
                for i, k in np.argwhere(distance <= limit):
                    a, b = sorted((int(first+i), int(indices[i, k])))
                    if a != b:
                        pairs.add((a, b, flip))
    return sorted(pairs)


def feature_match(a, b, flip):
    # Keep different exposures/frames. Use feature matches to place them in the same split.
    sift = cv2.SIFT_create(nfeatures=400, contrastThreshold=.025)

    def features(path, mirror):
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        small = cv2.resize(image, (360, 360))
        return sift.detectAndCompute(cv2.flip(small, 1) if mirror else small, None)

    ka, da = features(a.path, flip)
    kb, db = features(b.path, False)
    if min(len(ka), len(kb)) < 12:
        return 0
    matches = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .70 * n.distance]
    if len(matches) < 12:
        return 0
    src = np.float32([ka[m.queryIdx].pt for m in matches])
    dst = np.float32([kb[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=1.8)
    return 0 if matrix is None else int(inliers.sum())


class Groups:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        self.parent[self.find(j)] = self.find(i)


def select(c):
    usable = []
    for p in c.photos.values():
        if not p.source:
            require(p.path.is_relative_to(DENT), p.path)
            continue
        if p.problem or not p.labels:
            c.events.append(dict(reason="corrupt" if p.problem else "no_target_class",
                                 image=rel(p.path), detail=p.problem, labels=p.labels))
        else:
            usable.append(p)
    copies, groups = Groups(len(usable)), Groups(len(usable))
    seen = {}
    for i, p in enumerate(usable):
        j = seen.setdefault(p.sha, i)
        if i != j:
            copies.join(i, j)
            groups.join(i, j)
    pairs = candidates(usable)
    print(f"Checking {len(pairs)} candidate pairs", flush=True)

    def compare(pair):
        i, j, flip = pair
        a, b = usable[i], usable[j]
        if a.sha == b.sha:
            return "identical", 0
        if not flip and abs(a.thumb.astype(float) - b.thumb).mean() < 1:
            return "same_frame", 0
        n = feature_match(a, b, flip)
        return ("related" if n >= 12 else ""), n

    with ThreadPoolExecutor(WORKERS) as pool:
        for (i, j, flip), (kind, count) in zip(pairs, pool.map(compare, pairs)):
            if not kind:
                continue
            if kind != "related":
                copies.join(i, j)
            groups.join(i, j)
            c.pairs.append(dict(a=rel(usable[i].path), b=rel(usable[j].path),
                                kind=kind, mirror=bool(flip), inliers=count))

    by_copy = defaultdict(list)
    split_rank = defaultdict(int)
    for i, p in enumerate(usable):
        by_copy[copies.find(i)].append(i)
        root = groups.find(i)
        split_rank[root] = max(split_rank[root], SPLITS.index(p.split))
    result = []
    for indices in by_copy.values():
        # Keep the best resolution, then the more complete of two annotations.
        group = [usable[i] for i in indices]
        best = max(group, key=lambda p: (p.w * p.h, len(p.classes), len(p.labels), SPLITS.index(p.split)))
        best.split = SPLITS[split_rank[groups.find(indices[0])]]
        result.append(best)
        for p in group:
            if p is not best:
                c.events.append(dict(reason="duplicate_photo", image=rel(p.path), kept=rel(best.path),
                                     original_split=p.split, labels=p.labels))
    require(len({p.stem.lower() for p in result}) == len(result), "Name collision")
    require(len({p.sha for p in result}) == len(result), "Repeated image content")
    return result


def counts(photos):
    return dict(images=len(photos), boxes=sum(len(p.labels) for p in photos),
                images_by_class=[sum(i in p.classes for p in photos) for i in range(7)],
                boxes_by_class=[sum(row.startswith(f"{i} ") for p in photos for row in p.labels)
                                for i in range(7)])


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(c, selected, out):
    out.mkdir(parents=True, exist_ok=False)
    audit = out / "audit"
    audit.mkdir()
    for split in SPLITS:
        for d in ("images", "labels"):
            (out / d / split).mkdir(parents=True)

    def copy(p):
        image = out / "images" / p.split / p.filename
        label = out / "labels" / p.split / (p.stem + ".txt")
        raw = p.path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == p.sha, f"Source changed: {p.path}")
        with image.open("xb") as f:
            f.write(raw)
        with label.open("x", encoding="ascii", newline="\n") as f:
            f.write("\n".join(p.labels) + "\n")
        return dict(image=image.relative_to(out).as_posix(), source=p.source, src_image=rel(p.path),
                    annotation=p.annotation, original_split=p.original_split, split=p.split,
                    width=p.w, height=p.h, sha256=p.sha, boxes=len(p.labels),
                    classes=" ".join(map(str, sorted(p.classes))))

    print(f"Copying {len(selected)} images with converted labels", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(copy, selected))
    write_csv(audit / "manifest.csv", rows)
    write_csv(audit / "cpd_matches.csv", c.links)
    if c.pairs:
        write_csv(audit / "similar_pairs.csv", c.pairs)
    dump(audit / "exclusions.json", c.events)
    report = {
        "classes": [dict(id=i, name=name, ru=RU[i]) for i, name in enumerate(NAMES)],
        "mapping": {"cardd": CARDD_MAP, "cpd": CPD_MAP},
        "all": counts(selected),
        "added": counts([p for p in selected if p.source != "vehide"]),
        "source": {s: counts([p for p in selected if p.source == s]) for s in SOURCES},
        "split": {s: counts([p for p in selected if p.split == s]) for s in SPLITS},
        "vehide_before_filter": counts([p for p in c.photos.values() if p.source == "vehide"]),
        "input_objects": c.raw_classes, "ignored_objects": c.ignored,
        "excluded": Counter(row["reason"] for row in c.events),
        "split_changes": Counter(p.source for p in selected if p.split != p.original_split),
        "clipped_before_filter": c.clipped, "vehide_yolo_boxes_compared": c.checked_vehide,
        "cardd_boxes_checked_against_polygons": c.checked_cardd,
        "cpd_photos": len(c.links), "cpd_shared_lfs_pointers": sum(r["part_reference"] for r in c.links),
        "minimum_vertex_agreement": min(r["vertex_agreement"] for r in c.links),
        "maximum_left_half_mae": max(r["pixel_mae"] or 0 for r in c.links),
    }
    dump(audit / "summary.json", report)
    config = {s: f"images/{s}" for s in SPLITS} | {"nc": len(NAMES), "names": dict(enumerate(NAMES))}
    (out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(json.dumps(report["all"]), json.dumps(report["added"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output.resolve()
    require(not out.exists(), f"Output already exists: {out}")
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    cv2.setNumThreads(1)
    folders = [DATA / "vehide" / folder for folder, _ in VEHIDE_DIRS.values()]
    folders.extend(DATA / "cardd" / split for split in SPLITS)
    folders.extend(DENT / split / "images" for split in ("train", "valid", "test"))
    files = [p for folder in folders for p in sorted(folder.glob("*.jpg"))]
    print(f"Decoding and hashing {len(files)} input files", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        photos = {p.path: p for p in pool.map(inspect, files)}
    c = Conversion(photos)
    print("Converting VehiDE and cross-checking existing YOLO labels", flush=True)
    c.vehide()
    print("Checking CarDD annotations and matching CPD/car dent", flush=True)
    c.cardd()
    c.cpd()
    selected = select(c)
    publish(c, selected, out)


if __name__ == "__main__":
    main()
