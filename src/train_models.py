"""Run local model training in Colab or on a CUDA PC. No inference API."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from board_model import BoardPhotos, BoardUNet, SyntheticBoards


def train_person(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    if args.device != "cpu":
        from check_server import verify_cuda

        verify_cuda(int(args.device))
    start = time.perf_counter()
    if args.resume:
        model = YOLO(str(args.resume.resolve(strict=True)))
        model.train(resume=True, device=args.device)
    else:
        if not args.data:
            raise ValueError("Provide a verified dataset YAML with --data or supply --resume")
        data = Path(args.data).resolve(strict=True)
        model = YOLO(args.model, task="segment")
        if model.task != "segment":
            raise ValueError("--model must be YOLO segmentation weights")
        batch = int(args.batch) if args.batch.is_integer() else args.batch
        model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=batch, device=args.device,
                    project=str(args.out.resolve()), name=args.name, patience=args.patience, seed=42,
                    workers=args.workers, amp=args.device != "cpu", cache=False, mask_ratio=2,
                    close_mosaic=10, save_period=5, plots=True)
    run = Path(model.trainer.save_dir)
    weights = run / "weights" / "best.pt"
    if not weights.is_file():
        raise RuntimeError(f"Training did not produce {weights}")
    duration = time.perf_counter() - start
    recorded_epochs = 0
    results = run / "results.csv"
    if results.is_file():
        recorded_epochs = max(0, len(results.read_text(encoding="utf-8").splitlines()) - 1)
    (run / "training_summary.json").write_text(json.dumps({
        "invocation_seconds": round(duration, 2), "epochs_in_results": recorded_epochs,
        "resumed": bool(args.resume), "best": str(weights),
    }, indent=2), encoding="utf-8")
    print(f"Best weights: {weights} | elapsed {duration / 60:.1f} min")


def epoch(model: BoardUNet, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
          scaler: torch.amp.GradScaler, device: str) -> dict:
    training = optimizer is not None
    model.train(training)
    model_error = baseline_error = masked_values = 0.0
    edge_error = edge_baseline = edge_values = 0.0
    for inputs, targets, masks in tqdm(loader, leave=False):
        inputs, targets, masks = (data.to(device, non_blocking=True) for data in (inputs, targets, masks))
        with torch.set_grad_enabled(training):
            with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=scaler.is_enabled()):
                predicted = model(inputs)
            residual = predicted.float() - targets
            absolute = residual.abs()
            error = (absolute * masks).sum()
            count = masks.sum() * 3
            if training:
                # Keep small strokes from being drowned out by flat background pixels.
                edge_x = torch.maximum(masks[..., 1:], masks[..., :-1])
                edge_y = torch.maximum(masks[..., 1:, :], masks[..., :-1, :])
                grad_x = ((residual[..., 1:] - residual[..., :-1]).abs() * edge_x).sum() / (3 * edge_x.sum() + 1)
                grad_y = ((residual[..., 1:, :] - residual[..., :-1, :]).abs() * edge_y).sum() / (3 * edge_y.sum() + 1)
                loss = error / (count + 1) + 0.2 * (grad_x + grad_y) + 0.05 * (absolute * (1 - masks)).mean()
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        model_error += error.item()
        baseline_error += (((inputs[:, :3] - targets).abs()) * masks).sum().item()
        masked_values += count.item()
        # Local contrast emphasizes fine writing; include only pixels inside the hidden region.
        with torch.no_grad():
            gray = targets.mean(1, keepdim=True)
            contrast = torch.nn.functional.max_pool2d(gray, 3, 1, 1) + torch.nn.functional.max_pool2d(-gray, 3, 1, 1)
            edges = (contrast > .10) * masks
            edge_error += (absolute.detach() * edges).sum().item()
            edge_baseline += ((inputs[:, :3] - targets).abs() * edges).sum().item()
            edge_values += (edges.sum() * 3).item()
    return {"masked_mae": model_error / max(masked_values, 1),
            "flat_fill_mae": baseline_error / max(masked_values, 1),
            "edge_mae": edge_error / edge_values if edge_values else None,
            "flat_edge_mae": edge_baseline / edge_values if edge_values else None}


def train_board(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run check_server.py or choose --device cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    if args.pairs:
        from board_pairs import BoardPairs
        train_set = BoardPairs(args.pairs, "train")
        val_set = BoardPairs(args.pairs, "val")
    elif args.board_images:
        def images(folder: Path) -> list[Path]:
            return sorted(path for path in folder.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        train_files = images(args.board_images / "train")
        val_files = images(args.board_images / "val")
        if len(train_files) < 8 or len(val_files) < 2:
            raise RuntimeError("Put at least 8 train and 2 val board photos in separate train/val folders")
        train_set = BoardPhotos(train_files, args.samples, seed=10)
        val_set = BoardPhotos(val_files, max(100, args.samples // 10), seed=100000)
    else:
        train_set = SyntheticBoards(args.samples, seed=10)
        val_set = SyntheticBoards(max(100, args.samples // 10), seed=100000)
    use_cuda = args.device.startswith("cuda")
    settings = {"num_workers": args.workers, "pin_memory": use_cuda, "persistent_workers": args.workers > 0}
    training = DataLoader(train_set, batch_size=args.batch, shuffle=True, **settings)
    validation = DataLoader(val_set, batch_size=args.batch, **settings)
    model = BoardUNet().to(args.device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=args.device, weights_only=True)["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    best = float("inf")
    output = args.out / "board_inpaint.pt"
    history = []
    for number in range(1, args.epochs + 1):
        train_metrics = epoch(model, training, optimizer, scaler, args.device)
        val_metrics = epoch(model, validation, None, scaler, args.device)
        val_loss = val_metrics["masked_mae"]
        if val_metrics["edge_mae"] is not None:
            val_loss = .5 * (val_loss + val_metrics["edge_mae"])
        history.append({"epoch": number, "train": train_metrics, "val": val_metrics})
        print(f"Epoch {number}: val MAE={val_metrics['masked_mae']:.4f} | flat fill={val_metrics['flat_fill_mae']:.4f} | selection score={val_loss:.4f}", flush=True)
        if val_loss < best:
            best = val_loss
            temporary = output.with_suffix(".tmp")
            torch.save({"state_dict": model.state_dict(), "epoch": number, "val_loss": best,
                        "training_data": "paired examples" if args.pairs else ("user board photos" if args.board_images else "synthetic boards"),
                        "warning": "unseen writing may be incorrect"}, temporary)
            temporary.replace(output)
        (args.out / "board_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Board model: {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="task", required=True)
    person = sub.add_parser("person")
    person.add_argument("--data")
    person.add_argument("--epochs", type=int, default=40)
    person.add_argument("--batch", type=float, default=8.0)
    person.add_argument("--device", default="0")
    person.add_argument("--out", type=Path, default=Path("runs"))
    person.add_argument("--name", default="person")
    person.add_argument("--model", default="yolov8n-seg.pt")
    person.add_argument("--imgsz", type=int, default=640)
    person.add_argument("--workers", type=int, default=2)
    person.add_argument("--patience", type=int, default=15)
    person.add_argument("--resume", type=Path)
    board = sub.add_parser("board")
    board.add_argument("--epochs", type=int, default=12)
    board.add_argument("--batch", type=int, default=16)
    board.add_argument("--samples", type=int, default=3000)
    source = board.add_mutually_exclusive_group()
    source.add_argument("--board-images", type=Path, help="Directory of unobstructed board photos")
    source.add_argument("--pairs", type=Path, help="Paired data with samples.csv")
    board.add_argument("--init", type=Path, help="Previously trained board_inpaint.pt")
    board.add_argument("--device", default="cuda:0")
    board.add_argument("--out", type=Path, default=Path("runs"))
    board.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("epochs must be positive and workers non-negative")
    if args.task == "person":
        if not (args.device == "cpu" or args.device.isdigit()):
            parser.error("--device must be cpu or a GPU index")
        if not (args.batch == -1 or 0 < args.batch < 1 or args.batch >= 1 and args.batch.is_integer()):
            parser.error("--batch must be -1, a memory fraction between 0 and 1, or a positive integer")
        train_person(args)
    else:
        if args.batch < 1 or args.samples < 1:
            parser.error("--batch and --samples must be positive")
        train_board(args)


if __name__ == "__main__":
    main()
