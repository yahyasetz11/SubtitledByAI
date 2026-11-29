"""Standalone pre-flight test for the Reaction Caption model (no server needed).

Runs the exact same code path as the pipeline's caption stages —
detect -> merge -> style mapping -> local OCR — against a video you choose,
then writes visual proof you can eyeball before trusting the real job.

Usage (fish):
    cd ~/Documents/SubtitledByAI
    source .venv/bin/activate.fish
    python scripts/test_caption_model.py /path/to/video.mp4 --duration 30

Options:
    --start S          begin at S seconds (default 0)
    --duration S       test only S seconds (default: whole video)
    --conf F           detection confidence (default CAPTION_CONF / 0.4)
    --fps F            sampling rate (default CAPTION_FPS / 2)
    --device NAME      cpu (default) or cuda
    --preset NAME      context preset -> caption class/style family
                       (default sakurazaka_sokomagattara)
    --model PATH       override CAPTION_MODEL_PATH from .env
    --no-ocr           skip the OCR stage
    --max-previews N   annotated frames to save (default 24)

Output (./caption_model_test/<video-stem>/):
    preview_*.jpg      sampled frames with boxes + labels drawn
    crops/*.jpg        raw bbox crops fed to OCR
    segments.json      machine-readable segments (style, color, OCR text)
    report.md          human-readable summary

Put the mp4 wherever you like and pass its path — nothing else is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key) or default)
    except ValueError:
        return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test the Reaction Caption model on a video and preview the results.")
    parser.add_argument("video", type=Path, help="Path to the mp4 (or any cv2-readable video)")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--conf", type=float, default=_env_float("CAPTION_CONF", 0.4))
    parser.add_argument("--fps", type=float, default=_env_float("CAPTION_FPS", 2.0))
    parser.add_argument("--device", default=os.getenv("CAPTION_DEVICE") or "cpu")
    parser.add_argument("--preset", default="sakurazaka_sokomagattara")
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--max-previews", type=int, default=24)
    return parser.parse_args()


def save_previews(video_path: Path, detections: list[dict], out_dir: Path,
                  max_previews: int) -> list[Path]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    by_time: dict[float, list[dict]] = {}
    for det in detections:
        by_time.setdefault(round(det["time"], 2), []).append(det)
    times = sorted(by_time)[:max(0, max_previews)]
    saved = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        for det in by_time[t]:
            x1, y1, x2, y2 = (int(v) for v in det["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f'{det["class"]} {det["conf"]:.2f} {det["color"]}'
            origin = (x1, max(14, y1 - 8))
            cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 1, cv2.LINE_AA)
        out = out_dir / f"preview_{int(t * 1000):08d}.jpg"
        cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        saved.append(out)
    cap.release()
    return saved


def main() -> None:
    from app import captions

    args = parse_args()
    video = args.video.resolve()
    if not video.exists():
        raise SystemExit(f"Video tidak ditemukan: {video}")

    model_path = args.model or os.getenv("CAPTION_MODEL_PATH") or ""
    if not model_path.strip():
        raise SystemExit(
            "CAPTION_MODEL_PATH belum diisi di .env (atau pakai --model /path/best.pt).")
    model_path = model_path.strip()

    cap_map = captions.load_caption_map()
    entry = cap_map.get(args.preset)
    if entry is None:
        raise SystemExit(f"Preset '{args.preset}' tidak ada di config/caption_map.json")

    template = (Path(__file__).resolve().parent.parent / "context" / "template.ass") \
        .read_text(encoding="utf-8")
    palette = captions.parse_caption_styles(template)

    out_dir = Path("caption_model_test") / video.stem
    crop_dir = out_dir / "crops"

    print(f"Video   : {video}")
    print(f"Model   : {model_path}")
    print(f"Window  : start={args.start}s duration={'all' if args.duration is None else f'{args.duration}s'} "
          f"@ {args.fps} fps, conf {args.conf}, device {args.device}")
    t0 = time.time()
    model = captions.load_yolo_model(model_path, args.device)
    print(f"Model loaded in {time.time() - t0:.1f}s — classes: {model.names}")

    def on_progress(t: float) -> None:
        print(f"  ...detect {int(t)}s")

    t0 = time.time()
    detections, cross_hits = captions.detect_captions(
        video, model=model, conf=args.conf, fps_target=args.fps,
        device=args.device, crop_dir=crop_dir,
        expected_class=entry["class"], palette=palette,
        family=entry["style_family"], color_max_dist=_env_float("CAPTION_COLOR_MAX_DIST", 150.0),
        start=args.start, duration=args.duration, progress_cb=on_progress)
    detect_s = time.time() - t0
    print(f"Detections: {len(detections)} (cross-class ignored: {cross_hits}) "
          f"in {detect_s:.1f}s")
    if not detections:
        print("\nTidak ada caption terdeteksi. Coba: --conf 0.25, --fps 1, "
              "atau segmen video yang jelas ada ribbon-nya.")
        return

    segments = captions.merge_segments(
        detections, gap=_env_float("CAPTION_GAP", 1.1),
        min_duration=_env_float("CAPTION_MIN_DUR", 0.4),
        sample_interval=1.0 / max(args.fps, 0.1),
        family=entry["style_family"], palette=palette)
    print(f"Segments : {len(segments)}")
    print(f"Colors   : {dict(Counter(s['color'] for s in segments))}")
    print(f"Styles   : {dict(Counter(s['style'] for s in segments))}")

    if not args.no_ocr:
        ocr = captions.load_ocr(args.device)
        print(f"OCR      : MangaOCR ({args.device})...")
        t0 = time.time()
        for seg in segments:
            crop = crop_dir / seg["best"]["crop"]
            seg["jp_text"] = captions.run_ocr(crop, ocr) if crop.exists() else ""
        print(f"OCR done in {time.time() - t0:.1f}s "
              f"({sum(1 for s in segments if s.get('jp_text'))}/{len(segments)} terbaca)")

    (out_dir / "segments.json").write_text(
        json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    captions.write_report(segments, out_dir / "report.md", args.preset)
    previews = save_previews(video, detections, out_dir, args.max_previews)

    print("\n=== Caption preview ===")
    for seg in segments[:15]:
        span = (f"{captions.format_report_time(seg['start'])}"
                f"–{captions.format_report_time(seg['end'])}")
        print(f"  {span}  {seg['style']:<22} {seg.get('jp_text') or '(OCR kosong)'}")
    if len(segments) > 15:
        print(f"  ... +{len(segments) - 15} lagi (lihat report.md)")

    print(f"\nOutput   : {out_dir.resolve()}")
    print(f"           {len(previews)} preview frame, {len(segments)} crop, "
          f"report.md, segments.json")


if __name__ == "__main__":
    main()
