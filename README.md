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
| `best.keras` | Custom Keras OCR model (optional; falls back to CCT-S v2) |
| `lane_1.mp4` – `lane_4.mp4` | Sample traffic video footage |
| `plate_config.yaml` | OCR plate config (used by fallback model) |

## Usage

**Live webcam:**
```bash
python test.py --source 0
```

**Video file:**
```bash
python test.py --source lane_1.mp4
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | Video source (0=webcam, or file path) |
| `--conf` | `0.5` | YOLO detection confidence threshold |
| `--ocr-conf` | `0.7` | OCR confidence threshold |
| `--no-yolo` | off | Skip YOLO and run OCR on full frame |
| `--width` | `1280` | Display width |
| `--height` | `720` | Display height |

Press **Q** or **ESC** to quit. Detected plates are logged in the right sidebar and printed to the console.