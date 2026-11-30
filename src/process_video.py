"""Offline instructor removal from a recorded lecture video.

The local YOLO segmentation model identifies the instructor. Nearby video
frames provide real board pixels; the optional trained board model estimates
only the parts never visible in the search window.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from tqdm import tqdm

from board_model import inpaint_bgr, load_board_model
from alignment import features, homography, warp_candidate


def scale_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    width = min(w, max_width) // 2 * 2
    height = max(2, round(h * width / w / 2) * 2)
    return frame if (width, height) == (w, h) else cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def choose_index(boxes: np.ndarray, ids: np.ndarray | None, target_id: int | None,
                 pick: tuple[int, int] | None, previous: tuple[float, float] | None) -> tuple[int | None, int | None]:
    if len(boxes) == 0:
        return None, target_id
    if ids is not None and target_id is not None:
        found = np.where(ids == target_id)[0]
        if len(found):
            return int(found[0]), target_id
    if pick is not None:
        x, y = pick
        containing = [i for i, (x1, y1, x2, y2) in enumerate(boxes) if x1 <= x <= x2 and y1 <= y <= y2]
        if containing:
            index = max(containing, key=lambda i: (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]))
            return index, int(ids[index]) if ids is not None else target_id
        return None, target_id
    if previous is not None:
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        distances = np.linalg.norm(centers - np.array(previous), axis=1)
        widths_heights = boxes[:, 2:] - boxes[:, :2]
        close = np.flatnonzero(distances < 0.55 * np.linalg.norm(widths_heights, axis=1))
        if len(close) == 1:
            index = int(close[0])
            return index, int(ids[index]) if ids is not None else target_id
        return None, target_id
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    index = int(np.argmax(areas))
    return index, int(ids[index]) if ids is not None else target_id


def collect_frames(args: argparse.Namespace, directory: Path) -> tuple[int, int, float, int]:
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open input video: {args.input}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(source_fps) or source_fps <= 0:
        raise RuntimeError("Input video FPS is unavailable; convert it to a constant-frame-rate MP4 first")
    output_fps = min(float(args.fps), float(source_fps))
    model = YOLO(str(args.person_model))
    last_id: int | None = None
    previous: tuple[float, float] | None = None
    last_seen = -math.inf
    frame_number = 0
    saved = 0
    next_time = 0.0
    width = height = 0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    progress = tqdm(total=total or None, desc="Detecting instructor")
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        progress.update(1)
        timestamp = frame_number / source_fps
        frame_number += 1
        if timestamp + 0.5 / source_fps < next_time:
            continue
        next_time += 1 / output_fps
        frame = scale_frame(frame, args.max_width)
        height, width = frame.shape[:2]
        prediction = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                                 imgsz=args.imgsz, conf=args.conf, retina_masks=True,
                                 verbose=False, device=args.device)[0]
        mask = np.zeros((height, width), dtype=np.uint8)
        blocked = mask.copy()
        if prediction.boxes is not None and len(prediction.boxes) and prediction.masks is not None:
            boxes = prediction.boxes.xyxy.cpu().numpy()
            ids = prediction.boxes.id.int().cpu().numpy() if prediction.boxes.id is not None else None
            pick = (args.pick_x, args.pick_y) if args.pick_x is not None and previous is None else None
            if previous is not None and timestamp - last_seen > 1:
                keep = np.flatnonzero(ids == last_id) if ids is not None and last_id is not None else []
                selected = int(keep[0]) if len(keep) else None
            else:
                selected, last_id = choose_index(boxes, ids, last_id, pick, previous)
            masks = prediction.masks.data.byte().cpu().numpy()
            kernel = np.ones((9, 9), np.uint8)
            blocked = cv2.dilate(masks.max(axis=0) * 255, kernel)
            if selected is not None:
                x1, y1, x2, y2 = boxes[selected]
                previous = ((x1 + x2) / 2, (y1 + y2) / 2)
                last_seen = timestamp
                mask = cv2.dilate(masks[selected] * 255, kernel)
                other = np.arange(len(masks)) != selected
                if other.any():
                    mask[masks[other].any(axis=0)] = 0
        for name, pixels, extension in (("frame", frame, ".jpg"), ("mask", mask, ".png"), ("blocked", blocked, ".png")):
            ok, encoded = cv2.imencode(extension, pixels)
            if not ok:
                raise RuntimeError(f"Cannot encode temporary frame {saved}")
            (directory / f"{name}_{saved:07d}{extension}").write_bytes(encoded.tobytes())
        saved += 1
        if args.max_frames and saved >= args.max_frames:
            break
    capture.release()
    progress.close()
    if saved == 0:
        raise RuntimeError("No video frames were decoded")
    return width, height, output_fps, saved


def read_frame(directory: Path, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def decode(name: str, mode: int) -> np.ndarray:
        file = directory / f"{name}_{index:07d}"
        encoded = file.with_suffix(".jpg" if name == "frame" else ".png")
        if not encoded.exists():
            encoded = file  # Earlier detection caches used extensionless files.
        return cv2.imdecode(np.frombuffer(encoded.read_bytes(), dtype=np.uint8), mode)

    frame = decode("frame", cv2.IMREAD_COLOR)
    mask = decode("mask", cv2.IMREAD_GRAYSCALE)
    blocked = decode("blocked", cv2.IMREAD_GRAYSCALE)
    if frame is None or mask is None or blocked is None:
        raise RuntimeError(f"Missing temporary frame {index}")
    return frame, mask, blocked


def candidates_for(index: int, count: int, fps: float, seconds: float, limit: int,
                   cuts: list[float]) -> list[int]:
    radius = round(seconds * fps)
    segment = bisect_right(cuts, index / fps)
    first = math.ceil(cuts[segment - 1] * fps) if segment else 0
    last = math.ceil(cuts[segment] * fps) - 1 if segment < len(cuts) else count - 1
    past = max(0, min(radius, index - max(0, first)))
    future = max(0, min(radius, min(count - 1, last) - index))
    past_count = min(past, (limit + 1) // 2)
    future_count = min(future, limit - past_count)
    past_count = min(past, limit - future_count)
    before = [index - int(value) for value in np.linspace(1, past, past_count).round()]
    after = [index + int(value) for value in np.linspace(1, future, future_count).round()]
    return sorted(before + after, key=lambda candidate: (abs(candidate - index), candidate > index))


def reconstruct(frame: np.ndarray, hole: np.ndarray, blocked: np.ndarray, index: int,
                candidates: list[int], load, keypoints, fixed: bool, board_roi: np.ndarray,
                model, device: str, evidence: str = "either") -> tuple[np.ndarray, dict]:
    stats = dict(attempted=0, accepted=0, observed=0, conflict=0, unknown=0, inferred=0)
    if not hole.any():
        return frame, stats
    result = frame.copy()
    target_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eligible = hole & board_roi
    target_blocked = blocked | np.where(board_roi, 0, 255).astype(np.uint8)
    before, after = frame.copy(), frame.copy()
    seen_before, seen_after = np.zeros_like(hole), np.zeros_like(hole)
    for candidate in candidates:
        sample, seen = (before, seen_before) if candidate < index else (after, seen_after)
        remaining = eligible & ~seen
        if not remaining.any():
            continue
        stats["attempted"] += 1
        matrix = np.eye(3) if fixed else homography(keypoints(candidate), keypoints(index), hole.shape)
        if matrix is None:
            continue
        source, _, source_blocked = load(candidate)
        source_blocked = source_blocked | np.where(board_roi, 0, 255).astype(np.uint8)
        candidate_pixels = warp_candidate(source, source_blocked, target_gray, target_blocked, matrix)
        if candidate_pixels is None:
            continue
        stats["accepted"] += 1
        warped, valid = candidate_pixels
        fill = remaining & valid
        sample[fill] = warped[fill]
        seen[fill] = True
    disagreement = np.max(np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2) > 32
    conflict = seen_before & seen_after & disagreement
    use_before = seen_before & ~conflict
    use_after = seen_after & ~seen_before
    if evidence == "both":
        use_before &= seen_after
        use_after[:] = False
    result[use_before] = before[use_before]
    result[use_after] = after[use_after]
    missing = hole & ~(use_before | use_after)
    stats["observed"] = int(hole.sum() - missing.sum())
    stats["conflict"] = int(conflict.sum())
    stats["unknown"] = int(missing.sum())
    # A visible pattern distinguishes unresolved pixels from actual board pixels.
    yy, xx = np.ogrid[:hole.shape[0], :hole.shape[1]]
    pattern = ((xx + yy) // 9) % 2 == 0
    result[missing] = (94, 91, 85)
    result[missing & pattern] = (130, 125, 117)
    if model is not None:
        guess = missing & eligible & ~(seen_before | seen_after)
        if guess.any():
            model_input = result.copy()
            model_input[missing] = frame[missing]
            estimated = inpaint_bgr(model_input, missing.astype(np.uint8), model, device)
            result[guess] = estimated[guess]
            # Keep a sparse colored pattern on generated regions.
            mark = guess & (((xx + yy) % 21) == 0)
            result[mark] = (65, 165, 220)
            stats["inferred"] = int(guess.sum())
    return result, stats


def ffmpeg_writer(path: Path, source: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
               "-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "21", "-pix_fmt", "yuv420p", "-c:a", "aac", "-af", "apad", "-shortest", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def write_player(output: Path, report: dict) -> None:
    total = report["pixels_removed"]
    if total:
        marked = report["pixels_unresolved"] - report["pixels_inferred"]
        notice = (f"가림 픽셀 중 {report['pixels_observed_from_video'] / total:.1%}를 다른 프레임에서 가져왔습니다. "
                  f"회색 빗금 {marked / total:.1%}는 미확인, 주황색 선 {report['pixels_inferred'] / total:.1%}는 AI 추정입니다.")
    else:
        notice = "처리 구간에서 강사 마스크를 찾지 못했습니다."
    html = """<!doctype html><html lang=\"ko\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>강의 영상 | 강사 표시 전환</title><style>body{margin:0;background:#15191f;color:#f6f7f9;font:16px system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:20px}h1{font-size:22px}.stage{position:relative;aspect-ratio:16/9;background:black}
video{position:absolute;width:100%;height:100%;inset:0;object-fit:contain}video.hidden{opacity:0;pointer-events:none}
.controls{display:flex;gap:12px;align-items:center;margin:14px 0}button{padding:10px 16px;border:0;border-radius:8px;cursor:pointer}
input[type=range]{flex:1}p{color:#bac4d0;line-height:1.5}</style><main><h1>강의 영상</h1><div class=\"stage\">
<video id=\"on\" src=\"teacher_on.mp4\" playsinline preload=\"metadata\"></video>
<video id=\"off\" src=\"teacher_off.mp4\" playsinline preload=\"metadata\" class=\"hidden\" muted></video></div>
<div class=\"controls\"><button id=\"play\">재생</button><button id=\"toggle\">강사 끄기</button>
<input id=\"seek\" type=\"range\" min=\"0\" max=\"1000\" value=\"0\" aria-label=\"재생 위치\"><span id=\"time\">0:00</span></div>
<p>NOTICE</p><p>두 영상은 함께 재생됩니다. 재생 위치를 옮기면 동기화됩니다.</p></main><script>
const on=document.getElementById('on'),off=document.getElementById('off'),play=document.getElementById('play'),toggle=document.getElementById('toggle'),seek=document.getElementById('seek'),time=document.getElementById('time');
let shown=on;function stamp(s){return Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')}
async function start(){await Promise.allSettled([on.play(),off.play()]);play.textContent='일시정지'}
function pause(){on.pause();off.pause();play.textContent='재생'}
play.onclick=()=>shown.paused?start():pause();toggle.onclick=()=>{const next=shown===on?off:on;next.currentTime=shown.currentTime;
shown.classList.add('hidden');next.classList.remove('hidden');shown.muted=true;next.muted=false;shown=next;
toggle.textContent=shown===on?'강사 끄기':'강사 켜기';if(!on.paused&&!off.paused)next.play()};
seek.oninput=()=>{const duration=on.duration||off.duration;if(Number.isFinite(duration)){on.currentTime=off.currentTime=duration*seek.value/1000}};
on.ontimeupdate=()=>{const duration=on.duration;if(Number.isFinite(duration)&&duration>0){seek.value=String(1000*on.currentTime/duration);time.textContent=stamp(on.currentTime)+' / '+stamp(duration)};
if(Math.abs(on.currentTime-off.currentTime)>0.25)off.currentTime=on.currentTime};
on.onended=pause;off.onended=pause;
</script></html>"""
    (output / "player.html").write_text(html.replace("NOTICE", notice), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--stage", choices=("all","detect","restore"), default="all")
    parser.add_argument("--cache", type=Path, help="Reusable frames and masks folder for detect/restore")
    parser.add_argument("--person-model", type=Path)
    parser.add_argument("--board-model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("lecture_output"))
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--window-seconds", type=float, default=10,
                        help="Search this many seconds on each side for an unobstructed board")
    parser.add_argument("--max-candidates", type=int, default=20,
                        help="Maximum aligned nearby frames to try")
    parser.add_argument("--alignment", choices=("homography", "fixed"), default="homography")
    parser.add_argument("--evidence", choices=("both","either"), default="either",
                        help="either uses a valid unobstructed frame on either side; both is stricter but leaves more unknown pixels")
    parser.add_argument("--cut-seconds", type=float, nargs="*", default=[], metavar="SEC",
                        help="Do not copy pixels across known board erasures or edit boundaries")
    parser.add_argument("--board-rect", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Normalized board rectangle for a genuinely fixed camera")
    parser.add_argument("--pick-x", type=int)
    parser.add_argument("--pick-y", type=int)
    parser.add_argument("--max-frames", type=int, default=0, help="Short test; 0 means whole video")
    parser.add_argument("--device", default="cpu", help="cpu or 0 for YOLO CUDA")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("input video does not exist")
    if args.stage in ("detect","all") and not (args.person_model and args.person_model.is_file()):
        parser.error("Provide local --person-model weights for detection")
    if args.stage in ("detect","restore") and not args.cache:
        parser.error("Provide --cache for detect/restore")
    if args.stage == "detect" and args.cache.exists():
        parser.error("Choose a new cache folder for this detection run")
    if args.stage == "restore" and not (args.cache / "cache.json").is_file():
        parser.error("This cache has no complete detection run")
    if args.stage == "all" and args.cache:
        parser.error("Use --stage detect then restore when using --cache")
    if args.board_model and not args.board_model.is_file():
        parser.error("board model does not exist")
    if (args.pick_x is None) != (args.pick_y is None):
        parser.error("provide both --pick-x and --pick-y")
    if args.fps <= 0 or args.max_width < 256 or args.window_seconds < 0 or args.max_candidates < 0:
        parser.error("invalid processing settings")
    if not all(math.isfinite(value) and value >= 0 for value in [args.fps, args.window_seconds, *args.cut_seconds]):
        parser.error("FPS, window and cut values must be finite and non-negative")
    if args.board_rect:
        left, top, right, bottom = args.board_rect
        if args.alignment != "fixed" or not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            parser.error("--board-rect requires fixed alignment and valid normalized bounds")
    if args.device != "cpu" and (not args.device.isdigit() or not torch.cuda.is_available()
                                  or int(args.device) >= torch.cuda.device_count()):
        parser.error("Requested GPU is unavailable; run check_server.py or use --device cpu")
    if args.max_frames < 0 or args.imgsz < 32 or not 0 < args.conf <= 1:
        parser.error("invalid inference settings")
    cv2.setNumThreads(4)
    def digest(path):
        h=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""):
                h.update(block)
        return h.hexdigest()

    if args.stage == "detect":
        args.cache.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="detection_",dir=args.cache.parent) as temp:
            data=Path(temp)/"frames"
            data.mkdir()
            width,height,fps,count=collect_frames(args,data)
            metadata=dict(version=1,source_sha256=digest(args.input),weights_sha256=digest(args.person_model),
                          width=width,height=height,fps=fps,frames=count,requested_fps=args.fps,
                          imgsz=args.imgsz,confidence=args.conf,pick=[args.pick_x,args.pick_y],max_frames=args.max_frames)
            (data/"cache.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
            data.rename(args.cache)
        print(f"{count} frames and masks ready: {args.cache}")
        return
    if args.stage == "restore":
        metadata=json.loads((args.cache/"cache.json").read_text(encoding="utf-8"))
        if metadata.get("version")!=1 or digest(args.input)!=metadata.get("source_sha256"):
            parser.error("Cache version or source video hash does not match")
    args.output.mkdir(parents=True, exist_ok=True)
    inference_device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    board_model = load_board_model(args.board_model, inference_device) if args.board_model else None
    with tempfile.TemporaryDirectory(prefix="teacher_board_", dir=args.output) as temp:
        directory = Path(temp)
        frames = args.cache if args.stage == "restore" else directory
        if args.stage == "restore":
            width,height,fps,count=(metadata[k] for k in ("width","height","fps","frames"))
        else:
            width, height, fps, count = collect_frames(args, directory)
        roi = np.ones((height, width), dtype=bool)
        if args.board_rect:
            roi[:] = False
            roi[round(top * height):round(bottom * height), round(left * width):round(right * width)] = True
        cuts = sorted(set(args.cut_seconds))

        @lru_cache(maxsize=20)
        def load(index: int):
            return read_frame(frames, index)

        @lru_cache(maxsize=120)
        def keypoints(index: int):
            image, _, blocked = load(index)
            return features(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), blocked)

        report = {"frames": count, "frames_with_teacher_mask": 0, "output_fps": fps,
                  "output_size": [width, height], "alignment": args.alignment, "evidence": args.evidence,
                  "cuts_seconds": cuts, "board_rectangle": args.board_rect, "pixels_removed": 0,
                  "pixels_observed_from_video": 0, "pixels_unresolved": 0, "pixels_conflict": 0,
                  "pixels_inferred": 0, "alignment_attempted": 0, "alignment_accepted": 0}
        names = ("teacher_on.mp4", "teacher_off.mp4")
        writers = []
        try:
            for name in names:
                writers.append(ffmpeg_writer(directory / name, args.input, width, height, fps))
            with (directory / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
                log = csv.writer(handle)
                log.writerow(["frame", "seconds", "mask_pixels", "attempted", "accepted",
                              "observed", "conflict", "unknown", "inferred"])
                for index in tqdm(range(count), desc="Restoring board"):
                    frame, mask, blocked = load(index)
                    hole = mask > 0
                    nearby = candidates_for(index, count, fps, args.window_seconds, args.max_candidates, cuts)
                    restored, stats = reconstruct(frame, hole, blocked, index, nearby, load, keypoints,
                                                  args.alignment == "fixed", roi, board_model, inference_device,args.evidence)
                    removed = int(hole.sum())
                    report["frames_with_teacher_mask"] += int(removed > 0)
                    report["pixels_removed"] += removed
                    for field, stat in (("pixels_observed_from_video", "observed"),
                                        ("pixels_unresolved", "unknown"), ("pixels_conflict", "conflict"),
                                        ("pixels_inferred", "inferred"), ("alignment_attempted", "attempted"),
                                        ("alignment_accepted", "accepted")):
                        report[field] += stats[stat]
                    log.writerow([index, round(index / fps, 4), removed, *stats.values()])
                    for writer, image in zip(writers, (frame, restored)):
                        writer.stdin.write(image.tobytes())
        finally:
            for writer in writers:
                if writer.stdin:
                    writer.stdin.close()
            exit_codes = [writer.wait() for writer in writers]
        if any(exit_codes):
            raise RuntimeError(f"FFmpeg failed while writing video: {exit_codes}")
        for name in (*names, "frames.csv"):
            (directory / name).replace(args.output / name)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_player(args.output, report)
    print(f"Open {args.output / 'player.html'}")


if __name__ == "__main__":
    main()
