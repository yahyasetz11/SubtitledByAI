"""Reaction-caption pipeline: YOLO detect -> local OCR -> LLM translate (§captions).

Optional extra: ultralytics + manga-ocr (requirements-captions.txt). Every heavy
import happens lazily inside a function so the base app runs without them.

Flow per job (full mode, params["captions"] on):
  caption_detect    sample video at CAPTION_FPS, YOLO predict, merge hits into
                    Caption Segments (class + fill color + gap tolerance), save
                    one bbox crop per detection -> captions_detected.json
  caption_ocr       crop -> inward shrink -> navy-text mask (black-on-white) ->
                    MangaOCR (CPU) -> captions_ocr.json + captions_report.md
  caption_translate report text -> TRANSLATE_MODEL with show context + neighboring
                    dialogue -> captions_final.json; rendered by subtitle.render_ass
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from collections import Counter
from pathlib import Path

CAPTION_MAP_PATH = Path(__file__).parent.parent / "config" / "caption_map.json"
CONTEXT_DIR = Path(__file__).parent.parent / "context"

# Reaction Caption text is always dark navy on a saturated fill: keep dark,
# blue-dominant pixels as black-on-white so the OCR engine sees manga-like input.
MASK_VALUE_MAX = 130
MASK_SCALE = 2

# A sampled fill farther than this (Euclidean RGB) from every palette entry
# falls back to the family's White style instead of the forced nearest neighbor.
FALLBACK_COLOR_NAME = "White"
DEFAULT_COLOR_MAX_DIST = 150.0


class CaptionError(Exception):
    """Caption stage failure with a user-facing message."""


AUDIO_ONLY_EXTENSIONS = {".mp3", ".m4a", ".wav", ".flac", ".ogg"}


def load_caption_map() -> dict[str, dict]:
    """Show context preset -> {"class": <yolo class>, "style_family": <template family>}."""
    return json.loads(CAPTION_MAP_PATH.read_text(encoding="utf-8"))


def captions_available(model_path: str | None) -> bool:
    """True when the optional extra is installed and CAPTION_MODEL_PATH is set.

    Uses find_spec (no heavy import) so /api/config stays fast.
    """
    if not (model_path or "").strip():
        return False
    return all(importlib.util.find_spec(name) is not None
               for name in ("ultralytics", "manga_ocr", "cv2"))


# ---------------------------------------------------------------------------
# Template styles: family -> {color_name: (r, g, b)}
# ---------------------------------------------------------------------------

def parse_caption_styles(template_text: str) -> dict[str, dict[str, tuple[int, int, int]]]:
    """Parse Caption-* styles from template.ass: family -> {color: rgb}.

    `Caption-Red` -> family "Caption"; `Caption-Chokosaku-Red` -> family
    "Caption-Chokosaku". Non-Caption styles are ignored.
    """
    lines = template_text.splitlines()
    fields: list[str] = []
    for i, line in enumerate(lines):
        if line.strip().lower() == "[v4+ styles]":
            for j in range(i + 1, len(lines)):
                if lines[j].strip().lower().startswith("format:"):
                    fields = [f.strip().lower()
                              for f in lines[j].split(":", 1)[1].split(",")]
                    break
            break
    if "name" not in fields or "outlinecolour" not in fields:
        raise CaptionError("template.ass tidak memiliki [V4+ Styles] Format yang valid.")
    name_idx = fields.index("name")
    color_idx = fields.index("outlinecolour")

    palette: dict[str, dict[str, tuple[int, int, int]]] = {}
    for line in lines:
        if not line.startswith("Style:"):
            continue
        parts = [p.strip() for p in line.split(":", 1)[1].split(",")]
        if len(parts) <= max(name_idx, color_idx):
            continue
        name = parts[name_idx]
        if not name.startswith("Caption"):
            continue
        segments = name.split("-")
        if len(segments) < 2:
            continue
        family = "Caption" if len(segments) == 2 else "Caption-" + "-".join(segments[1:-1])
        color_name = segments[-1]
        rgb = _ass_color_to_rgb(parts[color_idx])
        if rgb is not None:
            palette.setdefault(family, {})[color_name] = rgb
    return palette


def _ass_color_to_rgb(value: str) -> tuple[int, int, int] | None:
    m = re.fullmatch(r"&H([0-9A-Fa-f]{2})?([0-9A-Fa-f]{6})", value.strip())
    if not m:
        return None
    hex6 = m.group(2)
    bb, gg, rr = int(hex6[0:2], 16), int(hex6[2:4], 16), int(hex6[4:6], 16)
    return (rr, gg, bb)


def nearest_color(rgb: tuple[int, int, int],
                  palette: dict[str, tuple[int, int, int]]) -> str | None:
    """Color name in `palette` with the smallest RGB distance to `rgb`."""
    if not palette:
        return None
    return min(palette, key=lambda name: _rgb_distance(rgb, palette[name]))


def classify_color(sampled: tuple[int, int, int],
                   palette: dict[str, tuple[int, int, int]],
                   max_dist: float) -> str:
    """Sampled fill -> palette color name, or the family's White fallback when
    nothing in the palette is within `max_dist` (Euclidean RGB)."""
    name = nearest_color(sampled, palette)
    if name is not None and _rgb_distance(sampled, palette[name]) <= max_dist * max_dist:
        return name
    return FALLBACK_COLOR_NAME


def _rgb_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def resolve_style(family: str, color: str,
                  palette: dict[str, dict[str, tuple[int, int, int]]]) -> str:
    """Style name for a family+color. Falls back to the family's nearest color
    (referenced against the base Caption family's RGB for that color), then to
    the base Caption family itself when the exact style is missing."""
    reference = palette.get("Caption", {}).get(color)
    for candidate_family in (family, "Caption"):
        colors = palette.get(candidate_family)
        if not colors:
            continue
        if color in colors:
            return f"{candidate_family}-{color}"
        if reference is not None:
            nearest = nearest_color(reference, colors)
            if nearest is not None:
                return f"{candidate_family}-{nearest}"
        return f"{candidate_family}-{next(iter(colors))}"
    raise CaptionError(
        f"template.ass tidak memiliki style Caption untuk family '{family}'.")


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def resolve_device(requested: str) -> str:
    """Return `cpu` when CUDA was requested but is unavailable in this torch
    build (e.g. Pascal GPUs on torch >= 2.8, or CPU-only wheels). Keeps jobs
    running instead of crashing; Windows users with a pinned cu118 build get
    their GPU, everyone else falls back cleanly."""
    if requested == "cpu" or not requested.startswith("cuda"):
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return requested
    except Exception:  # noqa: BLE001 - any torch import issue means no CUDA
        pass
    return "cpu"


def load_yolo_model(model_path: str, device: str):
    try:
        import cv2  # noqa: F401
        from ultralytics import YOLO
    except ImportError as exc:
        raise CaptionError(
            "Dukungan captions belum terpasang. Jalankan: "
            "pip install -r requirements-captions.txt") from exc
    return YOLO(model_path)


def sample_fill_color(frame, bbox: tuple[float, float, float, float]) -> tuple[int, int, int]:
    """Dominant interior color of a detected ribbon: shrink the bbox well past
    the border, take the most common quantized color, average its pixels."""
    import numpy as np

    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    ix1, iy1 = int(x1 + w * 0.25), int(y1 + h * 0.25)
    ix2, iy2 = int(x2 - w * 0.25), int(y2 - h * 0.25)
    interior = frame[max(0, iy1):max(1, iy2), max(0, ix1):max(1, ix2)]
    if interior.size == 0:
        return (255, 255, 255)
    quantized = (interior // 32).astype(np.uint8)
    packed = (quantized[:, :, 0].astype(int) << 12) | (quantized[:, :, 1].astype(int) << 6) \
        | quantized[:, :, 2].astype(int)
    flat = packed.reshape(-1)
    dominant = Counter(flat.tolist()).most_common(1)[0][0]
    mask = flat == dominant
    pixels = interior.reshape(-1, 3)[mask]
    # frame is BGR; report RGB
    return (int(pixels[:, 2].mean()), int(pixels[:, 1].mean()), int(pixels[:, 0].mean()))


def detect_captions(video_path: Path, *, model, conf: float, fps_target: float,
                    device: str, crop_dir: Path, expected_class: str,
                    palette: dict[str, dict[str, tuple[int, int, int]]],
                    family: str, color_max_dist: float = DEFAULT_COLOR_MAX_DIST,
                    start: float = 0.0, duration: float | None = None,
                    progress_cb=None) -> tuple[list[dict], int]:
    """Sample the video at `fps_target`, predict, keep `expected_class` hits.

    `start`/`duration` (seconds) limit the window — used by the standalone
    model-test script; the pipeline scans the whole video.

    Returns (detections, cross_class_hits). Each detection carries its sampled
    fill color name (White fallback when off-palette) and a saved bbox crop for
    the OCR stage.
    """
    import cv2

    colors = palette.get(family) or palette.get("Caption") or {}
    if not colors:
        raise CaptionError(f"template.ass tidak memiliki style untuk family '{family}'.")

    crop_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise CaptionError(f"Video tidak bisa dibuka: {video_path.name}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = 30.0
    interval = max(1, round(src_fps / fps_target))
    end_time = (start + duration) if duration else None
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * src_fps))

    detections: list[dict] = []
    cross_hits = 0
    crop_idx = 0
    index = int(start * src_fps)
    sampled = 0
    while True:
        if not cap.grab():
            break
        if index % interval:
            index += 1
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = index / src_fps
        if end_time is not None and t > end_time:
            break
        sampled += 1
        results = model.predict(frame, conf=conf, device=device, verbose=False)
        for box in results[0].boxes:
            cls_name = model.names.get(int(box.cls), str(int(box.cls)))
            if cls_name != expected_class:
                cross_hits += 1
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            color_name = classify_color(sample_fill_color(frame, (x1, y1, x2, y2)),
                                        colors, color_max_dist)
            crop = frame[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1]
            crop_idx += 1
            crop_name = f"det_{crop_idx:05d}_{int(round(t * 1000)):08d}.jpg"
            cv2.imwrite(str(crop_dir / crop_name), crop)
            detections.append({
                "time": round(t, 3),
                "class": cls_name,
                "conf": round(float(box.conf[0]), 4),
                "bbox": [round(v, 1) for v in (x1, y1, x2, y2)],
                "color": color_name,
                "crop": crop_name,
            })
        if progress_cb is not None and sampled % 100 == 0:
            progress_cb(t)
        index += 1
    cap.release()
    return detections, cross_hits


def merge_segments(detections: list[dict], *, gap: float, min_duration: float,
                   sample_interval: float, family: str,
                   palette: dict[str, dict[str, tuple[int, int, int]]]) -> list[dict]:
    """Group detections into Caption Segments.

    Same class + same fill color + gap <= `gap` seconds -> one segment. Ends are
    extended one sample interval (the caption stayed on until the next sample
    said otherwise) and clamped against the next segment's start.
    """
    if not detections:
        return []
    groups: list[dict] = []
    for det in sorted(detections, key=lambda d: d["time"]):
        if groups:
            last = groups[-1]
            if (det["class"] == last["class"] and det["color"] == last["color"]
                    and det["time"] - last["_last_t"] <= gap):
                last["_dets"].append(det)
                last["_last_t"] = det["time"]
                continue
        groups.append({"class": det["class"], "color": det["color"],
                       "_dets": [det], "_last_t": det["time"]})

    segments: list[dict] = []
    for group in groups:
        dets = group["_dets"]
        best = max(dets, key=lambda d: d["conf"])
        start = dets[0]["time"]
        end = dets[-1]["time"] + sample_interval
        if end - start < min_duration:
            continue
        segments.append({
            "start": start, "end": end, "class": group["class"],
            "color": group["color"],
            "style": resolve_style(family, group["color"], palette),
            "best": {"crop": best["crop"], "time": best["time"],
                     "bbox": best["bbox"], "conf": best["conf"]},
        })
    for i, seg in enumerate(segments):
        if i + 1 < len(segments):
            seg["end"] = min(seg["end"], segments[i + 1]["start"])
    for i, seg in enumerate(segments, start=1):
        seg["id"] = i
        seg["start"] = round(seg["start"], 3)
        seg["end"] = round(seg["end"], 3)
    return segments


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def load_ocr(device: str = "cpu"):
    """MangaOCR engine. CPU is the default and the only safe choice on GPUs
    that current torch CUDA builds no longer ship kernels for (e.g. Pascal)."""
    if device == "cpu":
        # Must be set before torch initializes CUDA; harmless if already set.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        from manga_ocr import MangaOcr
    except ImportError as exc:
        raise CaptionError(
            "OCR lokal belum terpasang. Jalankan: "
            "pip install -r requirements-captions.txt") from exc
    return MangaOcr()


def navy_mask_pil(img):
    """Dark + blue-dominant pixels -> black-on-white mask (PIL in, PIL out)."""
    import numpy as np
    from PIL import Image, ImageFilter

    arr = np.asarray(img.convert("RGB")).astype(int)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    value = arr.max(axis=2)
    text = (value < MASK_VALUE_MAX) & (b >= r)
    mask = Image.fromarray(np.where(text, 0, 255).astype("uint8"))
    mask = mask.filter(ImageFilter.MedianFilter(5))
    return mask.resize((mask.width * MASK_SCALE, mask.height * MASK_SCALE),
                       Image.Resampling.BICUBIC)


def run_ocr(crop_path: Path, ocr_engine) -> str:
    from PIL import Image

    img = Image.open(crop_path).convert("RGB")
    text = ocr_engine(navy_mask_pil(img))
    return " ".join(str(text).split())


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def format_report_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m, s = int(seconds // 60), seconds % 60
    return f"{m}:{s:04.1f}"


def write_report(segments: list[dict], path: Path, preset: str) -> None:
    lines = [
        "# Caption Report",
        "",
        f"Show: `{preset}` — {len(segments)} caption segment",
        "",
    ]
    for seg in segments:
        jp = seg.get("jp_text") or "_(OCR kosong)_"
        span = f"{format_report_time(seg['start'])}–{format_report_time(seg['end'])}"
        lines.append(f"- **{span}** ({seg['style']}) {jp}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

CAPTION_BATCH_SIZE = 50


def build_caption_system(context_md: str, members_md: str,
                         additional_context: str | None = None) -> str:
    result = (
        "Kamu menerjemahkan caption reaksi (tulisan hias di layar) dari variety "
        "show Jepang ke Bahasa Indonesia untuk overlay subtitle .ass. Caption "
        "biasanya pendek, ekspresif, dan memotong kalimat — terjemahkan natural "
        "dan singkat, bukan kalimat formal. Patuhi style guide dan ejaan nama "
        "seperti referensi berikut.\n\n"
        "=== KONTEKS & STYLE GUIDE ===\n" + context_md +
        "\n\n=== ROSTER MEMBER ===\n" + members_md
    )
    if additional_context:
        result += "\n\n=== KONTEKS VIDEO ===\n" + additional_context
    return result


def build_dialogue_context(rows: list[dict], segments: list[dict],
                           window: float = 10.0, max_lines: int = 3) -> dict[int, str]:
    """For each caption segment: neighboring translated dialogue within ±window."""
    dialogue = sorted(
        (r for r in rows if r.get("id_text")),
        key=lambda r: (float(r["start"]), float(r["end"])),
    )
    context: dict[int, str] = {}
    for seg in segments:
        near = [r for r in dialogue
                if float(r["end"]) >= seg["start"] - window
                and float(r["start"]) <= seg["end"] + window]
        if not near:
            continue
        near = near[:max_lines]
        lines = [f"  [{format_report_time(float(r['start']))}] "
                 f"{r.get('ja', '')} => {r['id_text']}" for r in near]
        context[seg["id"]] = "Dialog sekitar:\n" + "\n".join(lines)
    return context


def build_caption_user_prompt(segments: list[dict], dialogue_context: dict[int, str],
                              error_feedback: str | None = None) -> str:
    payload = json.dumps([{"id": seg["id"], "ja": seg["jp_text"]} for seg in segments],
                         ensure_ascii=False)
    blocks = ""
    for seg in segments:
        ctx = dialogue_context.get(seg["id"])
        if ctx:
            blocks += f"\n--- Konteks untuk id {seg['id']} ---\n{ctx}\n"
    schema_instr = (
        "Balas HANYA JSON dengan format:\n"
        '{"translations": [{"id": <id sama>, "id_text": "<terjemahan>"}]}\n'
        "Catatan:\n"
        "- Jumlah item di 'translations' HARUS SAMA PERSIS dengan id input.\n"
        "- Terjemahan caption: pendek, natural, boleh pakai imbuhan santai.\n"
    )
    prompt = (
        "Terjemahkan tiap caption berikut ke Bahasa Indonesia.\n"
        + schema_instr
        + ("\n=== KONTEKS DIALOG SEKITAR (referensi saja) ===\n" + blocks if blocks else "")
        + "\n=== CAPTION ===\n" + payload
    )
    if error_feedback:
        prompt = (f"Output sebelumnya SALAH ({error_feedback}). Perbaiki dan "
                  f"ikuti instruksi dengan tepat.\n\n" + prompt)
    return prompt


def translate_caption_batch(client, segments: list[dict], system: str, tracker,
                            dialogue_context: dict[int, str],
                            text_runner=None) -> dict[int, str]:
    """Translate one batch of Caption Segments with the translate.py retry flow."""
    from app.providers import call_with_retries
    from app.translate import TranslateError, parse_translation_response, validate_alignment

    if not segments:
        return {}
    expected_ids = [seg["id"] for seg in segments]

    def _request(error_feedback: str | None = None) -> tuple[dict[int, str], str]:
        user_prompt = build_caption_user_prompt(segments, dialogue_context,
                                                error_feedback=error_feedback)
        if text_runner is not None:
            response, model_used = text_runner(system, user_prompt)
        else:
            response = call_with_retries(
                lambda: client.generate(system=system, user=user_prompt))
            model_used = client.model
        if tracker is not None:
            tracker.add(model_used, response.input_tokens, response.output_tokens)
        try:
            mapping, _terms = parse_translation_response(response.text)
        except (json.JSONDecodeError, ValueError):
            mapping = {}
        return mapping, user_prompt

    mapping, _ = _request()
    error = validate_alignment(mapping, expected_ids)
    if error is None:
        return mapping

    retry, _ = _request(error_feedback=error)
    if validate_alignment(retry, expected_ids) is None:
        return retry

    mapping = {**mapping, **{k: v for k, v in retry.items() if k not in mapping}}
    by_id = {seg["id"]: seg for seg in segments}
    for missing_id in sorted(set(expected_ids) - set(mapping)):
        single, _ = _request()
        single = {k: v for k, v in single.items() if k == missing_id}
        if missing_id not in single:
            raise TranslateError(
                f"Gagal menerjemahkan caption id={missing_id} "
                f"({by_id[missing_id]['jp_text'][:40]}...) setelah fallback per-baris.")
        mapping[missing_id] = single[missing_id]
    return mapping


def translate_all_captions(client, segments: list[dict], system: str, tracker, *,
                           dialogue_rows: list[dict], batch_size: int = CAPTION_BATCH_SIZE,
                           text_runner=None, on_batch=None,
                           load_checkpoint=None, save_checkpoint=None) -> dict[int, str]:
    """Batched caption translation with per-batch checkpoints."""
    translatable = [seg for seg in segments if (seg.get("jp_text") or "").strip()]
    batches = [translatable[i:i + batch_size]
               for i in range(0, len(translatable), batch_size)]
    dialogue_context = build_dialogue_context(dialogue_rows, translatable)
    result: dict[int, str] = {}
    for idx, batch in enumerate(batches, start=1):
        ckpt = load_checkpoint(idx) if load_checkpoint else None
        if isinstance(ckpt, dict) and isinstance(ckpt.get("translations"), dict):
            raw = ckpt["translations"]
            mapping = {}
            for k, v in raw.items():
                try:
                    mapping[int(k)] = str(v)
                except (TypeError, ValueError):
                    pass
        else:
            mapping = translate_caption_batch(client, batch, system, tracker,
                                              dialogue_context,
                                              text_runner=text_runner)
            if save_checkpoint:
                save_checkpoint(idx, {"translations": mapping})
        result.update(mapping)
        if on_batch:
            on_batch(idx, len(batches))
    return result
