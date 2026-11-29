# SubtitledByAI

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-supported-2496ED?logo=docker&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-2.5_Pro%2FFlash-4285F4?logo=google&logoColor=white)
![yt-dlp](https://img.shields.io/badge/yt--dlp-latest-FF0000?logo=youtube&logoColor=white)

Aplikasi localhost untuk membuat subtitle Bahasa Indonesia (.ass / .srt) dari video variety show idol Jepang — transkripsi via Gemini 2.5 Pro, terjemahan via Gemini 2.5 Flash (atau GPT-4o / Claude).

![Preview](media/preview_page.png)

Mendukung tiga grup dengan pilihan show masing-masing:

| Grup | Show |
|---|---|
| Nogizaka46 | Nogizaka Kojichuu, Haishinchuu, Enchouchuu |
| Hinatazaka46 | Hinatazaka de Aimashou, Narimashou, Channel |
| Sakurazaka46 | Channel, Chokosaku, Sokomagattara |

---

## Cara menjalankan

### Opsi A — Docker (direkomendasikan)

Tidak perlu install Python atau ffmpeg secara manual.

**Prasyarat:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) sudah terinstal dan berjalan.

1. Salin `.env.example` menjadi `.env` lalu isi `GEMINI_API_KEY`.
2. Build image (hanya perlu sekali, atau setelah update kode):
   ```powershell
   docker compose build
   ```
3. Jalankan:
   ```powershell
   docker compose up
   ```
4. Buka <http://localhost:8000>.

Untuk menghentikan: `docker compose down`.

> **Catatan volumes:** `output/` (subtitle hasil), `context/` (roster & glossary), dan `cookie.txt` di-mount dari folder lokal — aman di-edit kapan saja tanpa rebuild, dan tidak hilang saat container dimatikan.

---

### Opsi B — Lokal (tanpa Docker)

**Prasyarat:** Python 3.11+ dan ffmpeg harus terpasang:
```powershell
winget install Gyan.FFmpeg   # lalu restart terminal
```

1. Buat virtual environment dan install dependensi:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Salin `.env.example` menjadi `.env` lalu isi `GEMINI_API_KEY`.
3. Jalankan server:
   ```powershell
   python -m uvicorn app.main:app --port 8000
   ```
4. Buka <http://127.0.0.1:8000>.

---

## Penggunaan

1. Pilih **Grup** (Nogizaka46 / Hinatazaka46 / Sakurazaka46).
2. Pilih **Show** — daftar otomatis menyesuaikan grup yang dipilih.
3. Pilih sumber: URL YouTube atau upload file (mp3/m4a/wav/mp4/mkv).
4. Pilih model terjemahan dan format output.
5. Klik **Mulai**. Progress tampil live; setelah selesai muncul link unduhan dan estimasi biaya token (~$0.20–$0.50 per episode).

`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` bersifat opsional — provider tanpa key tidak muncul di dropdown.

---

## Output per job (`output/{job_id}/`)

| File | Isi |
|---|---|
| `result.ass` / `result.srt` | Subtitle final |
| `transcript_jp.json` | Transkrip Jepang per ujaran |
| `translated_id.json` | Transkrip + terjemahan Indonesia |
| `flags.json` | Baris dengan CPS > 25 untuk dicek manual |
| `usage.json` | Akumulasi token & estimasi biaya |
| `source.mp4` | Video sumber (hanya jika "Simpan video" dicentang) |

---

## Jika gagal di tengah jalan

Klik **Coba lagi** di UI. Setiap tahap (download, normalisasi, chunking, transkripsi per chunk, translasi per batch) di-checkpoint ke disk — retry melanjutkan dari tahap yang gagal tanpa mengulang transkripsi yang sudah selesai.

Jika download YouTube gagal karena yt-dlp usang:
```powershell
pip install -U yt-dlp          # lokal
# atau, di Docker:
docker compose build --no-cache
```

---

## Konteks terjemahan

File di folder `context/` dibaca ulang **setiap job** — edit saja filenya, tidak perlu restart server.

| File | Isi |
|---|---|
| `context_{grup}_{show}.md` | Style guide + glossary per show |
| `members_{grup}.md` | Roster member per grup |
| `template.ass` | Style ASS (Comic Sans MS 66pt, 1920×1080) |

Saat membuat job, konteks ditentukan secara otomatis dari pilihan grup + show. Tersedia juga kolom **Context Override** (menggantikan seluruh file konteks) dan **Additional Context** (ditambahkan di akhir) untuk penyesuaian per-episode.

---

## Reaction Captions (opsional)

Fitur tambahan: mendeteksi **caption reaksi** (banner bentuk ribbon) yang menempel di layar, membaca teks Jepangnya dengan OCR lokal, menerjemahkannya, lalu menambahkannya ke `result.ass` dengan style `Caption-*` dari template — posisi & warna mengikuti style, timing mengikuti kemunculan caption di video.

### Cara mengaktifkan

1. Install extra (menambah ~1.5GB karena PyTorch):
   ```powershell
   pip install -r requirements-captions.txt
   ```
2. Latih/unduh model YOLO `sokosaku-ribbon` (dataset: proyek Caption Extract, training via Google Colab), lalu isi di `.env`:
   ```
   CAPTION_MODEL_PATH=C:\models\sokosaku-ribbon-v1.pt
   ```
3. Restart server — checkbox **Reaction Captions** muncul di form (hanya tampil bila extra + model siap).

### Alur

```
caption_detect   YOLO (CPU, 2 fps) → gabung deteksi jadi segmen caption (class + warna fill)
caption_ocr      crop terbaik per segmen → mask teks navy → MangaOCR lokal → captions_report.md
caption_translate  teks JP → model translasi (dengan konteks dialog sekitar) → teks ID
```

| File tambahan per job | Isi |
|---|---|
| `captions_report.md` | Laporan caption: timestamp, style, teks Jepang (bisa dibaca manusia) |
| `captions_final.json` | Segmen caption final + terjemahan |

Catatan:

- Show → class YOLO dipetakan di `config/caption_map.json` (Sokomagattara `sokosaku-ribbon`; Chokosaku/Channel/Sakura Meets mengikuti class yang akan dilatih berikutnya).
- Saat captions aktif, unduhan YouTube otomatis menyimpan video (deteksi butuh frame). Upload harus berupa video, bukan audio.
- `.srt` tidak berisi caption (SRT tidak mendukung style).
- Semua parameter (fps, confidence, gap, device) ada di `.env` — lihat tabel di bawah.

---

## Konfigurasi `.env`

Salin `.env.example` menjadi `.env` lalu sesuaikan nilainya.

### API Keys

| Variabel | Wajib | Keterangan |
|---|---|---|
| `GEMINI_API_KEY` | **Ya** | Untuk transkripsi dan translasi default |
| `OPENAI_API_KEY` | Tidak | Aktifkan provider GPT di dropdown |
| `ANTHROPIC_API_KEY` | Tidak | Aktifkan provider Claude di dropdown |

Provider tanpa API key tidak muncul di dropdown UI.

### Model

| Variabel | Default | Keterangan |
|---|---|---|
| `TRANSCRIBE_MODEL` | `gemini-2.5-pro` | Model Gemini untuk transkripsi |
| `TRANSLATE_MODEL_GEMINI` | `gemini-2.5-flash` | Model Gemini untuk translasi |
| `TRANSLATE_MODEL_OPENAI` | `gpt-4o` | Model OpenAI untuk translasi |
| `TRANSLATE_MODEL_ANTHROPIC` | `claude-sonnet-4-6` | Model Anthropic untuk translasi |
| `TIMING_MODEL` | `gemini-2.5-flash` | Model untuk koreksi timing (harus Gemini — butuh audio multimodal) |
| `QC_MODEL` | `gemini-2.5-flash` | Model untuk QC agent (harus Gemini — butuh audio multimodal) |

### Download YouTube

| Variabel | Default | Keterangan |
|---|---|---|
| `YTDLP_COOKIES_FILE` | _(kosong)_ | Path ke file cookies untuk video region-locked/membership. Isi path saja tanpa komentar inline, misal: `YTDLP_COOKIES_FILE=C:\cookies.txt` |

### Subtitle

| Variabel | Default | Keterangan |
|---|---|---|
| `SUB_MIN_DURATION` | `0.7` | Durasi minimum subtitle (detik) |
| `SUB_MAX_DURATION` | `7.5` | Durasi maksimum subtitle (detik) |
| `SUB_MERGE_GAP` | `0.5` | Gap antar baris yang digabung jika terlalu pendek (detik) |
| `SUB_CPS_FLAG` | `25` | Threshold karakter per detik — baris di atas nilai ini masuk `flags.json` |

### Chunking Audio

| Variabel | Default | Keterangan |
|---|---|---|
| `CHUNK_MIN_MINUTES` | `4` | Ukuran chunk minimum (menit). Chunk lebih kecil = akurasi timestamp lebih baik |
| `CHUNK_MAX_MINUTES` | `6` | Ukuran chunk maksimum (menit). Chunk lebih besar = lebih hemat API call |

### QC Agent

| Variabel | Default | Keterangan |
|---|---|---|
| `QC_WINDOW_SIZE` | `10` | Jumlah baris konteks sebelum/sesudah batch yang dikirim ke QC |
| `QC_BATCH_SIZE` | `20` | Jumlah ujaran per LLM call QC |

### Reaction Captions (opsional)

| Variabel | Default | Keterangan |
|---|---|---|
| `CAPTION_MODEL_PATH` | _(kosong)_ | Path ke model YOLO (.pt). Kosong = fitur nonaktif |
| `CAPTION_FPS` | `2` | Sampling frame per detik untuk deteksi |
| `CAPTION_CONF` | `0.4` | Confidence threshold deteksi |
| `CAPTION_GAP` | `1.1` | Gap maksimum (detik) antar deteksi yang digabung jadi satu caption |
| `CAPTION_MIN_DUR` | `0.4` | Durasi minimum (detik) satu caption |
| `CAPTION_DEVICE` | `cpu` | Device inferensi YOLO/OCR (`cpu` disarankan) |
| `CAPTION_BATCH_SIZE` | `50` | Caption per LLM call translasi |
| `CAPTION_COLOR_MAX_DIST` | `150` | Jarak RGB maksimum ke palette warna template; lebih jauh → fallback ke style `Caption-White` / `Caption-Chokosaku-White` |

---

## Menjalankan test

```powershell
python -m pytest -q
```
