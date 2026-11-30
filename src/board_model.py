"""Small locally trained board inpainting model and synthetic training data.

The network guesses pixels that no video frame reveals. Its guesses must never
be treated as a faithful transcription of unseen writing.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import Dataset


class Block(nn.Sequential):
    def __init__(self, inputs: int, outputs: int):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        )


class BoardUNet(nn.Module):
    """Small inpainting U-Net.

    ``residual=True`` starts as an exact flat-fill baseline: pixels outside
    the supplied hole are preserved and the final layer initially predicts a
    zero correction.  Keeping the former direct-output form is important for
    loading the already trained v1 checkpoint.
    """

    def __init__(self, residual: bool = False):
        super().__init__()
        self.residual = residual
        self.e1 = Block(4, 32)
        self.e2 = Block(32, 64)
        self.e3 = Block(64, 128)
        self.mid = Block(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.d3 = Block(256 + 128, 128)
        self.d2 = Block(128 + 64, 64)
        self.d1 = Block(64 + 32, 32)
        self.final = nn.Conv2d(32, 3, 1)
        if residual:
            # Exact flat-fill at step zero; optimisation learns only a
            # correction inside the masked region.
            nn.init.zeros_(self.final.weight)
            nn.init.zeros_(self.final.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        mid = self.mid(self.pool(e3))
        d3 = self.d3(torch.cat((nn.functional.interpolate(mid, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3), 1))
        d2 = self.d2(torch.cat((nn.functional.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), 1))
        d1 = self.d1(torch.cat((nn.functional.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), 1))
        if self.residual:
            base, mask = x[:, :3], x[:, 3:4]
            return (base + mask * torch.tanh(self.final(d1))).clamp(0, 1)
        return torch.sigmoid(self.final(d1))


def find_font() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/malgun.ttf",
    ]
    return next((item for item in candidates if Path(item).exists()), None)


class SyntheticBoards(Dataset):
    """Procedural board images; replace with real board photos for better results."""

    def __init__(self, length: int, seed: int = 0, size: int = 256):
        self.length, self.seed, self.size = length, seed, size
        self.font = find_font()

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = random.Random(self.seed + index)
        size = self.size
        background = rng.choice([(20, 50, 38), (18, 26, 32), (230, 230, 221), (245, 245, 240)])
        ink = (235, 235, 220) if background[0] < 100 else (15, 23, 28)
        board = Image.new("RGB", (size, size), background)
        draw = ImageDraw.Draw(board)
        phrases = ["a+b=c", "x²+y²", "E=mc²", "1 2 3", "f(x)=x+1", "수업", "오늘", "예제", "강의", "AI", "∑ x", "y=2x"]
        for _ in range(rng.randint(7, 18)):
            font = ImageFont.truetype(self.font, rng.randint(15, 37)) if self.font else ImageFont.load_default()
            x, y = rng.randint(-40, size - 40), rng.randint(-10, size - 18)
            draw.text((x, y), rng.choice(phrases), fill=ink, font=font, stroke_width=rng.choice([0, 0, 1]))
        for _ in range(rng.randint(4, 13)):
            points = [(rng.randint(0, size), rng.randint(0, size)) for _ in range(rng.randint(2, 5))]
            draw.line(points, fill=ink, width=rng.randint(1, 3), joint="curve")
        clean = np.asarray(board).astype(np.float32)
        noise = np.random.default_rng(self.seed + index).normal(0, rng.uniform(1, 9), clean.shape)
        clean = np.clip(clean + noise, 0, 255).astype(np.uint8)
        mask = Image.new("L", (size, size), 0)
        pen = ImageDraw.Draw(mask)
        cx, top = rng.randint(40, size - 40), rng.randint(-35, 100)
        radius = rng.randint(13, 27)
        pen.ellipse((cx - radius, top, cx + radius, top + 2 * radius), fill=255)
        pen.polygon([(cx - radius, top + 2 * radius), (cx + radius, top + 2 * radius),
                     (cx + rng.randint(22, 47), size + 10), (cx - rng.randint(22, 47), size + 10)], fill=255)
        for _ in range(2):
            pen.line((cx, top + 2 * radius, cx + rng.randint(-95, 95), top + rng.randint(50, 140)), fill=255, width=rng.randint(12, 24))
        mask_array = np.asarray(mask).astype(np.float32) / 255
        masked = clean.astype(np.float32) / 255
        fill = np.array(background, dtype=np.float32) / 255
        masked = masked * (1 - mask_array[..., None]) + fill * mask_array[..., None]
        inputs = np.concatenate((masked, mask_array[..., None]), axis=2)
        return (
            torch.from_numpy(inputs.transpose(2, 0, 1).astype(np.float32)),
            torch.from_numpy((clean.astype(np.float32) / 255).transpose(2, 0, 1)),
            torch.from_numpy(mask_array[None]),
        )


class BoardPhotos(Dataset):
    """Clean, unobstructed photos or extracted frames of the user's boards."""

    def __init__(self, files: list[Path], length: int, seed: int = 0, size: int = 256):
        if not files:
            raise ValueError("No board images were provided")
        self.files, self.length, self.seed, self.size = files, length, seed, size
        self.masks = SyntheticBoards(length, seed=seed, size=size)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = random.Random(self.seed + index)
        path = self.files[rng.randrange(len(self.files))]
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read board image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        side = min(h, w, rng.randint(self.size, max(self.size, min(h, w))))
        y, x = rng.randint(0, h - side), rng.randint(0, w - side)
        clean = cv2.resize(image[y:y + side, x:x + side], (self.size, self.size))
        _, _, mask_tensor = self.masks[index]
        mask = mask_tensor.numpy()[0]
        visible = clean.astype(np.float32) / 255
        fill = np.median(visible[mask == 0], axis=0) if np.any(mask == 0) else np.array([0.5] * 3)
        masked = visible * (1 - mask[..., None]) + fill * mask[..., None]
        inputs = np.concatenate((masked, mask[..., None]), 2)
        return torch.from_numpy(inputs.transpose(2, 0, 1).astype(np.float32)), \
            torch.from_numpy(visible.transpose(2, 0, 1).astype(np.float32)), mask_tensor


def load_board_model(path: str | Path, device: str) -> BoardUNet:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # Old checkpoints did not record an architecture and therefore use the
    # direct-output network that created them.  New residual checkpoints do.
    model = BoardUNet(residual=checkpoint.get("architecture") == "residual_v2").to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


@torch.inference_mode()
def inpaint_bgr(frame: np.ndarray, hole: np.ndarray, model: BoardUNet, device: str, tile: int = 256) -> np.ndarray:
    """Apply the model only to masked tiles; return BGR frame."""
    if not np.any(hole):
        return frame
    height, width = frame.shape[:2]
    result = frame.copy()
    step = tile - 32
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ys = list(range(0, max(1, height - tile + 1), step))
    xs = list(range(0, max(1, width - tile + 1), step))
    ys.append(max(0, height - tile))
    xs.append(max(0, width - tile))
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            local_hole = hole[y:y + tile, x:x + tile]
            if not np.any(local_hole):
                continue
            crop = rgb[y:y + tile, x:x + tile]
            h, w = crop.shape[:2]
            crop = cv2.copyMakeBorder(crop, 0, tile - h, 0, tile - w, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(local_hole.astype(np.float32), 0, tile - h, 0, tile - w, cv2.BORDER_CONSTANT)
            visible = crop.astype(np.float32) / 255
            visible[mask > 0] = np.median(visible[mask == 0], axis=0) if np.any(mask == 0) else 0.5
            tensor = torch.from_numpy(np.concatenate((visible, mask[..., None]), 2).transpose(2, 0, 1)[None]).float().to(device)
            prediction = (model(tensor)[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            local = result[y:y + h, x:x + w]
            generated = cv2.cvtColor(prediction[:h, :w], cv2.COLOR_RGB2BGR)
            local[local_hole.astype(bool)] = generated[local_hole.astype(bool)]
    return result
