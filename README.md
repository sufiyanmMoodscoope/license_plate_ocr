# Indian License Plate Recognition

Real-time license plate detection and OCR for Indian number plates using YOLO + custom Keras OCR.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
pip install fast_plate_ocr ultralytics onvif-zeep
```

### Build the C++ tracker (required)

The C++ plate tracker must be compiled for your Python version:

```bash
build_tracker.bat          # requires MSVC Build Tools
```

## Files

| File | Purpose |
|------|---------|
| `test.py` | Main detection + OCR pipeline |
| `requirements.txt` | Python dependencies |
| `license_plate.pt` | YOLO model for plate detection |
| `best.keras` | Custom Keras OCR model (tuned, preferred) |
| `last.keras` | Last checkpoint of the custom OCR model |
| `tracker/` | C++ Kalman filter + IoU tracker (pybind11) |
| `setup.py` | Build config for the C++ tracker |
| `model_config.yaml` | OCR model architecture config |
| `plate_config.yaml` | Plate parsing config (used by fallback model) |
| `train_augmentation.yaml` | Training augmentation settings |
| `hyper_params.json` | Hyperparameters used for training |
| `lane_1.mp4` – `lane_4.mp4` | Sample traffic video footage |

## How It Works

1. **Detection** — YOLO (`license_plate.pt`) locates license plates in each frame.
2. **Tracking** — C++ Kalman filter tracker keeps stable IDs across frames (predicts position on skipped frames, so boxes never blink).
3. **OCR** — The cropped plate is read by a custom Keras model (`best.keras`). If that file is missing, it falls back to the `fast_plate_ocr` CCT-S v2 global model (auto-downloaded from HuggingFace).
4. **Capture** — Each new plate detection saves a 3-panel collage (full vehicle / crop / recognized text) to `images/`.

Detected plates are validated against Indian HSRP and BH series formats.

## Usage

### Different sources

**Live webcam:**
```bash
python test.py --source 0
```

**Video file:**
```bash
python test.py --source lane_1.mp4
```

**RTSP / IP camera:**
```bash
python test.py --source "rtsp://admin:admin@192.168.1.213:554/rtsp/streaming?channel=01&subtype=A0"
```

FFmpeg is used for RTSP when available; falls back to OpenCV if not.

### Different approaches

**Direct OCR (default)** — crop goes straight to the model in memory:
```bash
python test.py --source lane_1.mp4 --ocr-mode direct
```

**Two-step OCR** — crop saved to disk (`crops/`), read back, then OCR (simulates separate capture + processing stages, useful for testing):
```bash
python test.py --source lane_1.mp4 --ocr-mode two-step
```

**ONVIF shutter control** — auto-applied for RTSP sources (default 1/8000s for blur-free captures):
```bash
python test.py --source "rtsp://..."                     # default 1/8000s
python test.py --source "rtsp://..." --shutter 0.002     # override to 1/500s
python test.py --source "rtsp://..." --onvif-user admin --onvif-pass secret
```

**Disable tracking** — raw YOLO boxes, no Kalman smoothing:
```bash
python test.py --source lane_1.mp4 --no-track
```

**Deblur control** — preprocessing sharpens plate crops before OCR:
```bash
python test.py --source lane_1.mp4 --deblur 1.0    # default strength
python test.py --source lane_1.mp4 --deblur 0      # disable
python test.py --source lane_1.mp4 --deblur 1.5    # stronger
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | Video source (`0` = webcam, file path, or RTSP URL) |
| `--conf` | `0.5` | YOLO detection confidence threshold |
| `--ocr-conf` | `0.7` | OCR confidence threshold for logging |
| `--no-yolo` | off | Skip YOLO detection and run OCR on the full frame |
| `--no-track` | off | Disable C++ tracker |
| `--track-iou` | `0.3` | Tracker IoU matching threshold |
| `--skip` | `3` | Process every Nth frame (YOLO + OCR) |
| `--ocr-mode` | `direct` | `direct` (in-memory) or `two-step` (save/read from disk) |
| `--deblur` | `1.0` | Deblur strength (0 disables) |
| `--onvif-ip` | auto | ONVIF camera IP (auto from RTSP URL) |
| `--onvif-user` | `admin` | ONVIF username |
| `--onvif-pass` | `admin` | ONVIF password |
| `--onvif-port` | `80` | ONVIF HTTP port |
| `--shutter` | `0.000125` | Shutter speed in seconds (1/8000s default) |
| `--width` | `1280` | Display width in pixels |
| `--height` | `720` | Display height in pixels |

### Custom OCR model

The script auto-detects `best.keras` in the current directory. To force using the fallback model instead, rename or remove `best.keras`:

```bash
# Use fallback model (CCT-S v2 global)
move best.keras best.keras.bak
python test.py --source lane_1.mp4
```

To switch back to your custom model:

```bash
move best.keras.bak best.keras
python test.py --source lane_1.mp4
```

## Output

- **Green box** — Valid Indian plate format with high confidence
- **Orange box** — Valid format but lower confidence (needs review)
- **Red box** — Low confidence detection
- **`images/`** — Collage per detected plate (full frame / crop / text)
- **`crops/`** — Individual plate crops (two-step mode only, throttled to 1 per 3s per track)

Press **Q** or **ESC** to quit. A sidebar shows all detected plates from the session; each detection is also printed to the console with a timestamp, confidence score, and validation status.
