# Indian License Plate Recognition

Real-time license plate detection and OCR for Indian number plates using YOLO + custom Keras OCR.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
pip install fast_plate_ocr ultralytics
```

## Files

| File | Purpose |
|------|---------|
| `test.py` | Main detection + OCR pipeline |
| `requirements.txt` | Python dependencies |
| `license_plate.pt` | YOLO model for plate detection |
| `best.keras` | Custom Keras OCR model (tuned, preferred) |
| `last.keras` | Last checkpoint of the custom OCR model |
| `model_config.yaml` | OCR model architecture config |
| `plate_config.yaml` | Plate parsing config (used by fallback model) |
| `train_augmentation.yaml` | Training augmentation settings |
| `hyper_params.json` | Hyperparameters used for training |
| `lane_1.mp4` – `lane_4.mp4` | Sample traffic video footage |

## How It Works

The pipeline runs in two stages:

1. **Detection** — YOLO (`license_plate.pt`) locates license plates in each frame.
2. **OCR** — The cropped plate is read by a custom Keras model (`best.keras`). If that file is missing, it falls back to the `fast_plate_ocr` CCT-S v2 global model (auto-downloaded from HuggingFace).

Detected plates are validated against Indian HSRP and BH series formats.

## Usage

### Live webcam
```bash
python test.py --source 0
```

### Video file
```bash
python test.py --source lane_1.mp4
```

### Run on multiple videos (manually)
```bash
python test.py --source lane_2.mp4
python test.py --source lane_3.mp4
python test.py --source lane_4.mp4
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | Video source (`0` = webcam, or path to video file) |
| `--conf` | `0.5` | YOLO detection confidence threshold |
| `--ocr-conf` | `0.7` | OCR confidence threshold for logging |
| `--no-yolo` | off | Skip YOLO detection and run OCR on the full frame |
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

Press **Q** or **ESC** to quit. A sidebar shows all detected plates from the session; each detection is also printed to the console with a timestamp, confidence score, and validation status.