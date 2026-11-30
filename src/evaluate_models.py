"""Compare pretrained and fine-tuned YOLO masks on the same held-out images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", default="yolov8s-seg.pt")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--device", default="0")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    candidate = args.candidate.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    comparison = {}
    for name, weights in (("baseline", args.baseline), ("fine_tuned", str(candidate))):
        model = YOLO(weights)
        if model.task != "segment":
            raise ValueError(f"{weights} is not a segmentation checkpoint")
        metrics = model.val(data=str(data), split=args.split, imgsz=args.imgsz, batch=4, rect=True,
                            classes=[0], device=args.device, plots=True, save_json=False,
                            project=str(output), name=name, workers=2)
        comparison[name] = {"weights": weights, "mask_map50_95": float(metrics.seg.map),
                            "mask_map50": float(metrics.seg.map50), "mask_mean_recall": float(metrics.seg.mr)}
    delta = {key: comparison["fine_tuned"][key] - comparison["baseline"][key]
             for key in ("mask_map50_95", "mask_map50", "mask_mean_recall")}
    report = {"split": args.split, "imgsz": args.imgsz, **comparison, "fine_tuned_minus_baseline": delta}
    (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
