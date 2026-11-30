"""Validate a one-class YOLO segmentation dataset and its source groups."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image
import yaml


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def validate(root: Path) -> dict:
    root = root.resolve()
    with (root / "groups.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"image", "group"} <= set(reader.fieldnames or []):
            raise ValueError("groups.csv requires image,group columns")
        groups = {}
        for row in reader:
            image = (row["image"] or "").strip().replace("\\", "/")
            group = (row["group"] or "").strip()
            if not image or not group or image in groups:
                raise ValueError(f"Invalid or duplicate entry in groups.csv: {row}")
            groups[image] = group
    group_split, checksums = {}, {}
    paths_seen = set()
    stats = {}
    for split in SPLITS:
        images = sorted(path for path in (root / "images" / split).rglob("*") if path.suffix.lower() in EXTENSIONS)
        stats[split] = {"images": len(images), "positive_images": 0, "instances": 0, "groups": 0}
        used_groups = set()
        for image in images:
            relative = image.relative_to(root).as_posix()
            paths_seen.add(relative)
            group = groups.get(relative)
            if group is None:
                raise ValueError(f"Missing source group for {relative}")
            if group_split.setdefault(group, split) != split:
                raise ValueError(f"Group {group!r} occurs in more than one split")
            used_groups.add(group)
            digest = hashlib.sha256(image.read_bytes()).digest()
            if checksums.setdefault(digest, relative) != relative:
                raise ValueError(f"Exact duplicate: {relative} and {checksums[digest]}")
            with Image.open(image) as decoded:
                decoded.verify()
            label = root / "labels" / image.relative_to(root / "images").with_suffix(".txt")
            rows = label.read_text(encoding="utf-8-sig").splitlines()
            objects = 0
            for line_number, row in enumerate(rows, 1):
                fields = row.split()
                if not fields:
                    continue
                if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 != 1:
                    raise ValueError(f"{label}:{line_number} needs class 0 and at least three x y pairs")
                xy = list(map(float, fields[1:]))
                if not all(math.isfinite(value) and 0 <= value <= 1 for value in xy):
                    raise ValueError(f"{label}:{line_number} has invalid normalized coordinates")
                points = list(zip(xy[::2], xy[1::2]))
                area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])))
                if area <= 1e-8:
                    raise ValueError(f"{label}:{line_number} has a degenerate polygon")
                objects += 1
            stats[split]["positive_images"] += int(objects > 0)
            stats[split]["instances"] += objects
        stats[split]["groups"] = len(used_groups)
        if not stats[split]["positive_images"]:
            raise ValueError(f"{split} needs at least one labeled person image")
    extra = set(groups) - paths_seen
    if extra:
        raise ValueError(f"groups.csv refers to missing images: {sorted(extra)[:5]}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        stats = validate(args.root)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Dataset check failed: {exc}\n")
    config = {"path": str(args.root.resolve()), "names": {0: "person"}}
    config.update({split: f"images/{split}" for split in SPLITS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    args.output.with_suffix(".audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Usable dataset YAML: {args.output}")


if __name__ == "__main__":
    main()
