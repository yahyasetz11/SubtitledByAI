"""Tests for the Reaction Captions pipeline (all heavy deps mocked)."""
import json
from pathlib import Path

import pytest

from app import captions, pipeline, providers
from app.providers import LLMResponse
from app.subtitle import SubEvent, render_ass

_MINI_TEMPLATE = """[Script Info]
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Comic Sans MS,80,&H00FFFFFF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,4,4,2,60,60,45,1
Style: Caption-White,Comic Sans MS,65,&H00671116,&H000000FF,&H00FAFEFF,&H96000000,-1,0,0,0,100,100,0,0,1,4,4,3,60,100,250,1
Style: Caption-Red,Comic Sans MS,65,&H00671116,&H000000FF,&H00494DFF,&H96000000,-1,0,0,0,100,100,0,0,1,4,4,3,60,100,250,1
Style: Caption-Chokosaku-White,Comic Sans MS,65,&H00000000,&H000000FF,&H00FFFFFF,&H96000000,-1,0,0,0,100,100,0,0,1,4,4,3,60,100,250,1
"""


@pytest.fixture
def palette():
    return captions.parse_caption_styles(_MINI_TEMPLATE)


def test_parse_caption_styles(palette):
    assert set(palette) == {"Caption", "Caption-Chokosaku"}
    assert set(palette["Caption"]) == {"White", "Red"}
    assert palette["Caption"]["Red"] == (255, 77, 73)
    assert palette["Caption-Chokosaku"]["White"] == (255, 255, 255)


def test_ass_color_to_rgb():
    assert captions._ass_color_to_rgb("&H00494DFF") == (255, 77, 73)
    assert captions._ass_color_to_rgb("&H494DFF") == (255, 77, 73)
    assert captions._ass_color_to_rgb("not-a-color") is None


def test_nearest_color(palette):
    assert captions.nearest_color((250, 80, 60), palette["Caption"]) == "Red"
    assert captions.nearest_color((255, 255, 240), palette["Caption"]) == "White"


def test_classify_color_fallback_to_white():
    colors = {"White": (255, 254, 250), "Red": (255, 77, 73), "Pink": (255, 147, 223)}
    # magenta-ish fill sits near Pink (~100) -> stays Pink within the threshold
    assert captions.classify_color((230, 60, 180), colors, 150) == "Pink"
    # same fill with a tight threshold -> nothing close enough -> White fallback
    assert captions.classify_color((230, 60, 180), colors, 50) == "White"
    # near-black is far from every palette entry -> White
    assert captions.classify_color((10, 10, 10), colors, 150) == "White"


def test_resolve_style_white_fallback_is_family_aware(palette):
    # off-palette fills are named "White"; the family decides which White style
    assert (captions.resolve_style("Caption", "White", palette) == "Caption-White")
    assert (captions.resolve_style("Caption-Chokosaku", "White", palette)
            == "Caption-Chokosaku-White")


def test_resolve_style_exact_and_fallbacks(palette):
    assert captions.resolve_style("Caption", "Red", palette) == "Caption-Red"
    # Chokosaku family has only White; "Red" falls back via the base family's RGB
    assert (captions.resolve_style("Caption-Chokosaku", "Red", palette)
            == "Caption-Chokosaku-White")
    # Unknown family -> base family
    assert captions.resolve_style("Caption-Ghost", "Red", palette) == "Caption-Red"


def _det(t, cls="sokosaku-ribbon", color="Red", conf=0.9, crop="c.jpg"):
    return {"time": t, "class": cls, "conf": conf, "bbox": [0, 0, 100, 40],
            "color": color, "crop": crop}


def test_merge_segments_merges_and_splits(palette):
    dets = [
        _det(2.0), _det(2.5), _det(3.0),          # one segment (gap 0.5 <= 1.1)
        _det(4.5, color="Blue"),                   # different color -> new segment
        _det(6.0, cls="other-ribbon"),             # different class -> new segment
        _det(10.0),                                # gap 4.0 > 1.1 -> new segment
    ]
    segs = captions.merge_segments(
        dets, gap=1.1, min_duration=0.4, sample_interval=0.5,
        family="Caption", palette=palette)
    assert len(segs) == 4
    assert [s["color"] for s in segs] == ["Red", "Blue", "Red", "Red"]
    assert segs[0]["start"] == 2.0 and segs[0]["end"] == 3.5  # last + one interval
    assert segs[0]["end"] <= segs[1]["start"]                 # clamped, no overlap
    assert [s["id"] for s in segs] == [1, 2, 3, 4]
    assert segs[0]["style"] == "Caption-Red"
    # "Blue" has no style and no base-family reference -> stable first-style fallback
    assert segs[1]["style"] == "Caption-White"


def test_merge_segments_drops_too_short(palette):
    dets = [_det(1.0)]
    segs = captions.merge_segments(
        dets, gap=1.1, min_duration=1.0, sample_interval=0.5,
        family="Caption", palette=palette)
    assert segs == []
    segs = captions.merge_segments(
        dets, gap=1.1, min_duration=0.4, sample_interval=0.5,
        family="Caption", palette=palette)
    assert len(segs) == 1


def test_sample_fill_color_ignores_text():
    pytest.importorskip("numpy")
    import numpy as np

    frame = np.zeros((120, 300, 3), dtype=np.uint8)
    frame[:, :] = (40, 40, 220)      # red fill (BGR)
    frame[40:80, 100:200] = (110, 40, 20)  # navy "text" block
    rgb = captions.sample_fill_color(frame, (0, 0, 300, 120))
    assert abs(rgb[0] - 220) <= 5 and abs(rgb[1] - 40) <= 5 and abs(rgb[2] - 40) <= 5


def test_navy_mask_separates_text_from_fill():
    pytest.importorskip("numpy")
    import numpy as np
    from PIL import Image

    img = np.full((10, 10, 3), (230, 60, 180), dtype=np.uint8)  # magenta fill (RGB)
    img[2:8, 2:8] = (40, 40, 110)      # navy text block
    img[0, 0] = (60, 40, 30)           # dark warm pixel (hair) -> not text
    mask = captions.navy_mask_pil(Image.fromarray(img))
    arr = np.asarray(mask)
    assert arr.min() == 0 and arr.max() == 255
    # fill row (original y=0, x=4..7 -> resized 0:2, 8:16) stays white
    assert arr[0:2, 8:16].mean() == 255
    # navy block interior (original (3..4, 3..4) -> resized 7:9) turns black
    assert arr[7:9, 7:9].mean() < 128


def test_write_report(tmp_path):
    segs = [{"id": 1, "start": 61.0, "end": 63.5, "style": "Caption-Red",
             "jp_text": "こんにちは"}]
    path = tmp_path / "captions_report.md"
    captions.write_report(segs, path, "sakurazaka_sokomagattara")
    text = path.read_text(encoding="utf-8")
    assert "1:01.0–1:03.5" in text and "Caption-Red" in text and "こんにちは" in text


def test_render_ass_caption_style_layer():
    events = [
        SubEvent(start=1.0, end=2.0, text="dialog", type="dialogue"),
        SubEvent(start=1.5, end=2.5, text="caption", type="caption",
                 style="Caption-Red"),
    ]
    out = render_ass(sorted(events, key=lambda e: e.start), _MINI_TEMPLATE)
    lines = [ln for ln in out.splitlines() if ln.startswith("Dialogue:")]
    assert lines[0].startswith("Dialogue: 0,0:00:01.00,0:00:02.00,Default,")
    assert lines[1].startswith("Dialogue: 1,0:00:01.50,0:00:02.50,Caption-Red,")


def test_captions_available_requires_model_path():
    assert captions.captions_available(None) is False
    assert captions.captions_available("") is False


def test_config_caption_defaults():
    cfg = providers.Config.load()
    assert cfg.caption_device == "cpu"
    assert cfg.caption_fps == 2.0
    assert cfg.caption_color_max_dist == 150.0
    assert cfg.caption_model_path is None


# ---------------------------------------------------------------------------
# Pipeline wiring: full job with captions enabled, everything heavy faked.
# ---------------------------------------------------------------------------

_FAKE_UTTS_IDS = None


def test_full_job_with_captions(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    pipeline.JOBS.clear()

    def fake_download(url, job_dir, *, save_mp4, cookies_file):
        path = job_dir / ("source.mp4" if save_mp4 else "source.m4a")
        path.write_bytes(b"av-data")
        return path

    monkeypatch.setattr("app.audio.download_youtube", fake_download)
    monkeypatch.setattr("app.audio.normalize_audio", lambda s, d: d.write_bytes(b"mp3"))
    monkeypatch.setattr("app.audio.get_duration", lambda p: 200.0)
    monkeypatch.setattr("app.audio.detect_silences", lambda p, t: [])
    monkeypatch.setattr("app.audio.cut_chunk",
                        lambda s, d, a, b: d.write_bytes(b"chunk"))
    monkeypatch.setattr("app.transcribe.transcribe_chunk",
                        lambda *a, **kw: [pipeline.transcribe.Utterance(
                            id=1, start=1.0, end=2.0, type="dialogue", ja="あ")])
    monkeypatch.setattr("app.translate.translate_batch",
                        lambda client, utts, system, tracker, **kw:
                        {u.id: f"ID-{u.id}" for u in utts})
    monkeypatch.setattr("app.timing.reanchor_all",
                        lambda utts, chunks, d, gemini, tracker, **kw: (utts, []))
    monkeypatch.setattr("app.qc.run_qc_all",
                        lambda gemini, rows, audio_path, tmp, system, tracker, **kw:
                        (rows, []))

    def fake_detect(video_path, *, model, conf, fps_target, device, crop_dir,
                    expected_class, palette, family,
                    color_max_dist=150.0, progress_cb=None):
        crop_dir.mkdir(parents=True, exist_ok=True)
        (crop_dir / "det_00001_00002000.jpg").write_bytes(b"jpg")
        dets = [
            {"time": 2.0, "class": expected_class, "conf": 0.9,
             "bbox": [0.0, 0.0, 100.0, 40.0], "color": "Red",
             "crop": "det_00001_00002000.jpg"},
            {"time": 2.5, "class": expected_class, "conf": 0.8,
             "bbox": [0.0, 0.0, 100.0, 40.0], "color": "Red",
             "crop": "det_00001_00002000.jpg"},
        ]
        return dets, 2

    monkeypatch.setattr(captions, "captions_available", lambda path: True)
    monkeypatch.setattr(captions, "load_yolo_model", lambda p, d: object())
    monkeypatch.setattr(captions, "detect_captions", fake_detect)
    monkeypatch.setattr(captions, "load_ocr", lambda device: (lambda img: "こんにちは"))
    monkeypatch.setattr(captions, "run_ocr", lambda crop, engine: "こんにちは")

    def fake_translate_all(client, segments, system, tracker, **kw):
        return {s["id"]: f"CAP-{s['id']}" for s in segments}

    monkeypatch.setattr(captions, "translate_all_captions", fake_translate_all)

    params = {"mode": "full", "source": "url", "url": "https://youtu.be/x",
              "save_mp4": False, "captions": True, "output_format": "both",
              "group": "sakurazaka",
              "context_preset": "sakurazaka_sokomagattara"}
    job = pipeline.create_job(params)
    pipeline.run_job(job.id)

    assert job.status == "done", job.error
    stages = [e["stage"] for e in job.events]
    assert "caption_detect" in stages and "caption_ocr" in stages \
        and "caption_translate" in stages
    # captions enabled -> video saved even though save_mp4 is False
    assert (job.dir / "source.mp4").exists()

    detected = json.loads((job.dir / "captions_detected.json").read_text(encoding="utf-8"))
    assert len(detected) == 1 and detected[0]["style"] == "Caption-Red"

    final = json.loads((job.dir / "captions_final.json").read_text(encoding="utf-8"))
    assert final[0]["id_text"] == "CAP-1"

    report = (job.dir / "captions_report.md").read_text(encoding="utf-8")
    assert "こんにちは" in report

    ass_text = (job.dir / "result.ass").read_text(encoding="utf-8")
    assert "Dialogue: 1," in ass_text and "Caption-Red" in ass_text
    assert "CAP-1" in ass_text


def test_caption_detect_skips_unknown_preset(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    pipeline.JOBS.clear()
    job = pipeline.create_job({"captions": True, "context_preset": "nogizaka_kojichuu",
                               "group": "nogizaka", "mode": "full",
                               "source": "file", "original_filename": "x.mp4",
                               "output_format": "ass"})
    (job.dir / "source.mp4").write_bytes(b"v")
    segs = pipeline._stage_caption_detect(job, providers.Config.load(),
                                          job.dir / "source.mp4")
    assert segs == []
    assert (job.dir / "captions_detected.json").exists()
    skipped = [e for e in job.events
               if e["stage"] == "caption_detect" and "dilewati" in e.get("message", "")]
    assert skipped


def test_caption_detect_requires_video(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    pipeline.JOBS.clear()
    job = pipeline.create_job({"captions": True, "mode": "full",
                               "context_preset": "sakurazaka_sokomagattara",
                               "source": "file", "original_filename": "x.mp3",
                               "output_format": "ass"})
    (job.dir / "source.mp3").write_bytes(b"a")
    with pytest.raises(pipeline.PipelineError, match="video sumber"):
        pipeline._stage_caption_detect(job, providers.Config.load(), job.dir / "source.mp3")


def test_caption_ocr_checkpoint_reuses_json(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    pipeline.JOBS.clear()
    job = pipeline.create_job({"captions": True, "mode": "full"})
    segs = [{"id": 1, "start": 1.0, "end": 2.0, "class": "sokosaku-ribbon",
             "color": "Red", "style": "Caption-Red",
             "best": {"crop": "x.jpg", "time": 1.0, "bbox": [0, 0, 1, 1], "conf": 0.9}}]
    (job.dir / "captions_ocr.json").write_text(
        json.dumps([{**seg, "jp_text": "メモ"} for seg in segs], ensure_ascii=False),
        encoding="utf-8")
    calls = []
    monkeypatch.setattr(captions, "load_ocr",
                        lambda d: (lambda img: calls.append(1) or "never"))
    cfg = providers.Config.load()
    result = pipeline._stage_caption_ocr(job, cfg, segs)
    assert result[0]["jp_text"] == "メモ" and not calls
    assert (job.dir / "captions_report.md").exists()


def test_translate_caption_batch_retry_and_fallback():
    responses = [
        LLMResponse(text=json.dumps({"translations": [{"id": 1, "id_text": "a"}]}),
                    input_tokens=1, output_tokens=1),
        LLMResponse(text=json.dumps(
            {"translations": [{"id": 1, "id_text": "a"}, {"id": 2, "id_text": "b"}]}),
            input_tokens=1, output_tokens=1),
    ]
    calls = []

    def runner(system, user):
        calls.append(user)
        return responses[len(calls) - 1], "fake-model"

    segs = [{"id": 1, "jp_text": "あ"}, {"id": 2, "jp_text": "い"}]
    mapping = captions.translate_caption_batch(
        None, segs, "sys", tracker=None,
        dialogue_context={}, text_runner=runner)
    assert mapping == {1: "a", 2: "b"}
    assert "SALAH" in calls[1]  # retry prompt carries error feedback


def test_translate_all_captions_checkpoints():
    saved = {}

    def save_ckpt(idx, payload):
        saved[idx] = payload

    segs = [{"id": i, "jp_text": f"t{i}"} for i in range(1, 4)]
    mapping = captions.translate_all_captions(
        None, segs, "sys", tracker=None, dialogue_rows=[],
        batch_size=2, text_runner=lambda s, u: (
            LLMResponse(text=json.dumps({"translations": [
                {"id": seg["id"], "id_text": f"ID-{seg['id']}"}
                for seg in segs]}), input_tokens=1, output_tokens=1), "m"),
        load_checkpoint=lambda idx: saved.get(idx),
        save_checkpoint=save_ckpt)
    assert mapping == {1: "ID-1", 2: "ID-2", 3: "ID-3"}
    assert 1 in saved and 2 in saved


def test_translate_all_captions_skips_empty_ocr():
    segs = [{"id": 1, "jp_text": ""}, {"id": 2, "jp_text": "い"}]
    seen = []

    def runner(system, user):
        seen.append(user)
        return LLMResponse(text=json.dumps(
            {"translations": [{"id": 2, "id_text": "ID-2"}]}),
            input_tokens=1, output_tokens=1), "m"

    mapping = captions.translate_all_captions(
        None, segs, "sys", tracker=None, dialogue_rows=[],
        text_runner=runner)
    assert mapping == {2: "ID-2"}
    assert '"id": 1' not in seen[0]
