"""Verify the GPU with actual CUDA and TorchVision operations."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import torch
import torchvision


def verify_cuda(index: int = 0) -> None:
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError("CUDA device unavailable. Check nvidia-smi and the PyTorch/CUDA installation.")
    device = torch.device(f"cuda:{index}")
    gpu = torch.cuda.get_device_properties(device)
    print(f"{gpu.name} | VRAM {gpu.total_memory / 2 ** 30:.1f} GiB | compute {gpu.major}.{gpu.minor}")
    print(f"PyTorch {torch.__version__} | TorchVision {torchvision.__version__} | CUDA wheel {torch.version.cuda}")
    print(f"Wheel GPU architectures: {torch.cuda.get_arch_list()}")
    sample = torch.ones((128, 128), device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        result = sample @ sample
    assert result[0, 0].item() == 128
    boxes = torch.tensor([[0, 0, 8, 8], [1, 1, 8, 8]], dtype=torch.float32, device=device)
    assert torchvision.ops.nms(boxes, torch.tensor([0.9, 0.5], device=device), 0.4).tolist() == [0]
    torch.cuda.synchronize(device)
    print(f"CUDA, AMP, NMS OK | OpenCV {cv2.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()
    verify_cuda()
    print(f"Free space at {args.workspace}: {shutil.disk_usage(args.workspace).free / 2 ** 30:.1f} GiB")
