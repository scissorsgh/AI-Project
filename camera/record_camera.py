"""Record a USB webcam on the PC while tracking a selected instructor.

Arduino receives only normalized X,Y errors over USB serial. Video is saved
on the PC as an AVI file. This minimal recorder does not capture microphone
audio; see README for recording audio with a separate application.
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


class CameraRecorder:
    def __init__(self, camera: int, output: Path, width: int, height: int):
        self.capture = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            self.capture = cv2.VideoCapture(camera)
        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open webcam index {camera}")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        actual_width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 5 <= fps <= 60 else 30.0
        output.parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"MJPG"), self.fps,
                                      (actual_width, actual_height))
        if not self.writer.isOpened():
            self.capture.release()
            raise RuntimeError(f"Cannot create recording: {output}")
        self.latest: np.ndarray | None = None
        self.sequence = 0
        self.lock = threading.Lock()
        self.running = False
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                self.running = False
                break
            self.writer.write(frame)
            with self.lock:
                self.latest = frame
                self.sequence += 1

    def snapshot(self) -> tuple[np.ndarray | None, int]:
        with self.lock:
            return (self.latest.copy() if self.latest is not None else None), self.sequence

    def stop(self) -> None:
        self.running = False
        if self.thread:
            self.thread.join(timeout=3)
        self.capture.release()
        self.writer.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("recording.avi"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--port", help="Arduino serial port, for example COM3")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("--model must be a trained YOLO segmentation .pt file")
    serial_port = None
    if args.port:
        import serial
        serial_port = serial.Serial(args.port, 115200, timeout=1)
        time.sleep(2)  # Arduino commonly resets when the serial port opens.
    recorder = CameraRecorder(args.camera, args.output, args.width, args.height)
    model = YOLO(str(args.model))
    state: dict = {"target_id": None, "clicked": None, "boxes": np.empty((0, 4)), "ids": None}

    def click(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        boxes, ids = state["boxes"], state["ids"]
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            if x1 <= x <= x2 and y1 <= y <= y2:
                state["target_id"] = int(ids[index]) if ids is not None else None
                state["clicked"] = index
                return

    cv2.namedWindow("Instructor tracking", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Instructor tracking", click)
    recorder.start()
    last_sequence = -1
    print(f"Recording to {args.output}. Click the instructor to select; press Q to stop.")
    try:
        while recorder.running:
            frame, sequence = recorder.snapshot()
            if frame is None or sequence == last_sequence:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                time.sleep(0.01)
                continue
            last_sequence = sequence
            prediction = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                                     imgsz=args.imgsz, conf=0.25, device=args.device, verbose=False)[0]
            if prediction.boxes is None:
                continue
            boxes = prediction.boxes.xyxy.cpu().numpy()
            ids = prediction.boxes.id.int().cpu().numpy() if prediction.boxes.id is not None else None
            state["boxes"], state["ids"] = boxes, ids
            target = None
            if len(boxes):
                if state["target_id"] is not None and ids is not None:
                    found = np.where(ids == state["target_id"])[0]
                    target = int(found[0]) if len(found) else None
                if target is None and state["clicked"] is not None and state["clicked"] < len(boxes):
                    target = state["clicked"]
                    state["clicked"] = None
                if target is None and state["target_id"] is None:
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    target = int(np.argmax(areas))
                if target is not None and ids is not None:
                    state["target_id"] = int(ids[target])
            x_error = y_error = 0
            if target is not None:
                x1, y1, x2, y2 = boxes[target].astype(int)
                center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                h, w = frame.shape[:2]
                x_error = int(np.clip((center_x - w / 2) / (w / 2) * 1000, -1000, 1000))
                y_error = int(np.clip((center_y - h / 2) / (h / 2) * 1000, -1000, 1000))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 60), 3)
                cv2.putText(frame, f"target {state['target_id']}", (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 60), 2)
            if serial_port:
                serial_port.write(f"{x_error},{y_error}\n".encode("ascii"))
            cv2.putText(frame, f"X={x_error} Y={y_error} | click teacher | Q: quit", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Instructor tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        recorder.stop()
        if serial_port:
            serial_port.write(b"0,0\n")
            serial_port.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
