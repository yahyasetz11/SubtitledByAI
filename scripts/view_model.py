"""YOLO caption model viewer: play an mp4 in a window with bounding boxes drawn.

Usage (fish):
    cd ~/Documents/SubtitledByAI
    source .venv/bin/activate.fish
    python scripts/view_model.py /path/to/video.mp4

Keys in the window:
    q / ESC   quit
    space     pause / resume
    f         step one frame (while paused)

Flags:
    --model PATH    override CAPTION_MODEL_PATH from .env
    --conf F        detection confidence   (default CAPTION_CONF / 0.4)
    --device NAME   cpu (default) or cuda
    --start S       begin at S seconds
    --duration S    stop after S seconds of playback (default: whole video)
    --every N       run inference every Nth frame, held boxes in between
                    (default 3 — keeps CPU playback near real-time)
    --frames N      stop after N frames (quick spot-check)
    --scale F       display size multiplier (0.5 = half size; detection still
                    runs on the full-resolution frame). The window is also
                    freely resizable by dragging its edges.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()
# OpenCV's Qt build has no wayland plugin; pin the xcb (XWayland) backend so the
# window opens without the "platform plugin wayland" warning on Wayland desktops.
os.environ["QT_QPA_PLATFORM"] = "xcb"

WINDOW = "YOLO caption test | q=quit space=pause f=step"


def _timecode(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play an mp4 with YOLO caption boxes.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0.0,
                        help="begin at S seconds (default 0)")
    parser.add_argument("--duration", type=float, default=None,
                        help="stop after S seconds of playback")
    parser.add_argument("--model", default=(os.getenv("CAPTION_MODEL_PATH") or "").strip() or None)
    parser.add_argument("--conf", type=float,
                        default=float(os.getenv("CAPTION_CONF") or 0.4))
    parser.add_argument("--device", default=(os.getenv("CAPTION_DEVICE") or "cpu").strip())
    parser.add_argument("--every", type=int, default=3)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="display size multiplier, e.g. 0.5 (default 1.0)")
    return parser.parse_args()


def scale_frame(frame, scale: float):
    import cv2

    if scale == 1.0:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def draw(frame, boxes, conf: float, timecode: str, every: int) -> None:
    import cv2

    for (x1, y1, x2, y2), box_conf, cls in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{cls} {box_conf:.2f}"
        origin = (x1, max(14, y1 - 8))
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 1, cv2.LINE_AA)
    hud = f"{timecode} | boxes {len(boxes)} | conf {conf} | infer every {every}"
    cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    import cv2

    args = parse_args()
    if not args.video.exists():
        raise SystemExit(f"Video tidak ditemukan: {args.video}")
    if not args.model:
        raise SystemExit("CAPTION_MODEL_PATH belum diisi di .env (atau pakai --model).")

    from app.captions import load_yolo_model, resolve_device

    device = resolve_device(args.device)
    if device != args.device:
        print(f"CAPTION_DEVICE={args.device} tidak tersedia di build torch ini — fallback ke cpu.")
    model = load_yolo_model(args.model, device)
    print(f"Model: {args.model} | device {device} | conf {args.conf}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Video tidak bisa dibuka: {args.video}")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))

    frame_idx = 0
    boxes: list[tuple[tuple[int, int, int, int], float, str]] = []
    paused = False
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print(f"Video selesai ({frame_idx} frame).")
                break
            frame_idx += 1
            timecode = _timecode(args.start + frame_idx / fps)
            if frame_idx % args.every == 1 or not boxes:
                results = model.predict(frame, conf=args.conf, device=device,
                                        verbose=False)
                boxes = [(tuple(int(v) for v in b.xyxy[0]), float(b.conf[0]),
                          model.names.get(int(b.cls), "?"))
                         for b in results[0].boxes]
            draw(frame, boxes, args.conf, timecode, args.every)
            cv2.imshow(WINDOW, scale_frame(frame, args.scale))
            if args.duration is not None and frame_idx >= args.duration * fps:
                print(f"Stop di {timecode} (--duration).")
                break
            if args.frames is not None and frame_idx >= args.frames:
                print(f"Stop di frame {frame_idx} (--frames).")
                break

        key = cv2.waitKey(0 if paused else 1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif paused and key == ord("f"):
            ok, frame = cap.read()
            if ok:
                frame_idx += 1
                timecode = _timecode(args.start + frame_idx / fps)
                results = model.predict(frame, conf=args.conf, device=device,
                                        verbose=False)
                boxes = [(tuple(int(v) for v in b.xyxy[0]), float(b.conf[0]),
                          model.names.get(int(b.cls), "?"))
                         for b in results[0].boxes]
                draw(frame, boxes, args.conf, timecode, args.every)
                cv2.imshow(WINDOW, scale_frame(frame, args.scale))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
