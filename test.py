import cv2
import argparse
import time
import re
import os
import subprocess
import threading
import numpy as np
from collections import deque
from ultralytics import YOLO
from tracker.plate_tracker import PlateTracker

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CUSTOM_KERAS_PATH = 'best.keras'
PLATE_CONFIG      = 'plate_config.yaml'
YOLO_MODEL_PATH   = 'license_plate.pt'

# Fallback: official CCT-S v2 global model (60+ countries, auto-downloads from HuggingFace)
FALLBACK_OCR_MODEL = 'cct-s-v2-global-model'

# From error log — your model's exact specs
MODEL_INPUT_H  = 64
MODEL_INPUT_W  = 128
MODEL_INPUT_CH = 3      # RGB
MODEL_SEQ_LEN  = 10     # character slots
MODEL_VOCAB    = 37     # 26 letters + 10 digits + 1 blank

# Vocabulary: digits + uppercase letters (standard fast_plate_ocr order)
VOCAB = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['_']   # 37 chars

HSRP_PATTERN = re.compile(r'^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{4}$')
BH_PATTERN   = re.compile(r'^\d{2}BH\d{4}[A-Z]{1,2}$')

# ─────────────────────────────────────────────
# DISPLAY CONFIG
# ─────────────────────────────────────────────
WINDOW_NAME     = 'Indian License Plate Recognizer'
BOX_VALID       = (0, 255, 0)
BOX_CHECK       = (0, 165, 255)
BOX_LOW         = (0, 0, 255)
FONT            = cv2.FONT_HERSHEY_SIMPLEX
SIDEBAR_W       = 320


# ─────────────────────────────────────────────
# OCR BACKEND
# ─────────────────────────────────────────────
class OCRBackend:
    def __init__(self):
        self.mode  = None
        self.model = None

        if os.path.isfile(CUSTOM_KERAS_PATH):
            self._load_custom()
        else:
            print(f'[INFO] {CUSTOM_KERAS_PATH} not found — downloading fallback model.')
            self._load_fallback()

    # ── Custom loader ─────────────────────────────────────────────────────
    def _load_custom(self):
        """
        Load best.keras using fast_plate_ocr's own Keras environment
        so all custom layers (MaxBlurPooling2D, TransformerBlock, etc.)
        are already registered before load_model() is called.
        """
        try:
            # Import fast_plate_ocr layers first — this registers them with Keras
            import fast_plate_ocr.train.model.layers  # noqa: F401

            import keras
            print(f'[INFO] Loading custom model via Keras {keras.__version__}: {CUSTOM_KERAS_PATH}')
            self.model = keras.models.load_model(CUSTOM_KERAS_PATH, compile=False)
            self.mode  = 'custom'
            print('[INFO] Custom model loaded successfully.')
            print(f'[INFO]   Input : {self.model.input_shape}')
            print(f'[INFO]   Output: {self.model.output_shape}')

        except Exception as e:
            print(f'[WARN] Custom model load failed: {e}')
            print(f'[WARN] Falling back to {FALLBACK_OCR_MODEL} (downloading if needed)...')
            self._load_fallback()

    # ── Fallback loader (CCT-S v2 global, 60+ countries) ─────────────────
    def _load_fallback(self):
        """
        Load the official CCT-S v2 global model via fast_plate_ocr.
        On first run it auto-downloads from HuggingFace Hub (~few MB).
        """
        from fast_plate_ocr import LicensePlateRecognizer
        print(f'[INFO] Loading fallback OCR model: {FALLBACK_OCR_MODEL}')
        print('[INFO] (First run will download from HuggingFace Hub — please wait...)')
        self.model = LicensePlateRecognizer(
            FALLBACK_OCR_MODEL,
            plate_config_path=PLATE_CONFIG if os.path.isfile(PLATE_CONFIG) else None
        )
        self.mode = 'fallback'
        print(f'[INFO] Fallback OCR model loaded: {FALLBACK_OCR_MODEL}')

    # ── Unified inference ─────────────────────────────────────────────────
    def run(self, crop):
        if self.mode == 'custom':
            return self._run_custom(crop)
        return self._run_fallback(crop)

    def _run_fallback(self, crop):
        results = self.model.run(crop, return_confidence=True)
        out = []
        for pred in results:
            text = pred.text if hasattr(pred, 'text') else str(pred)
            conf = pred.confidence if hasattr(pred, 'confidence') else 1.0
            out.append((text, float(conf)))
        return out

    def _run_custom(self, crop):
        # ── Preprocess ────────────────────────────────────────────────────
        img = cv2.resize(crop, (MODEL_INPUT_W, MODEL_INPUT_H))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # model expects RGB
        img = img.astype('float32')                   # Rescaling layer inside model handles /255
        img = np.expand_dims(img, axis=0)             # (1, 64, 128, 3)

        # ── Inference ─────────────────────────────────────────────────────
        raw = self.model.predict(img, verbose=0)

        # Output is dict {'plate': array} or plain array
        if isinstance(raw, dict):
            raw = raw['plate']                        # (1, 10, 37)

        raw = np.squeeze(raw)                         # (10, 37)

        # ── Decode ────────────────────────────────────────────────────────
        indices    = np.argmax(raw, axis=-1)          # (10,)
        char_confs = raw[np.arange(MODEL_SEQ_LEN), indices]
        mean_conf  = float(np.mean(char_confs))

        chars = []
        for idx in indices:
            ch = VOCAB[idx] if idx < len(VOCAB) else ''
            if ch != '_':                             # skip blank token
                chars.append(ch)

        text = ''.join(chars).strip()
        return [(text, mean_conf)]


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def validate_plate(text):
    text = text.replace('_', '').strip().upper()
    if HSRP_PATTERN.match(text) or BH_PATTERN.match(text):
        return text, True
    return text, False


# ─────────────────────────────────────────────
# FFMPEG RTSP CAPTURE
# ─────────────────────────────────────────────
class FFmpegCapture:
    def __init__(self, url, width=1280, height=720):
        self.url = url
        self.width = width
        self.height = height
        self.process = None
        self.buf = deque(maxlen=10)
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self._start()

    def _start(self):
        cmd = [
            'ffmpeg',
            '-rtsp_transport', 'tcp',
            '-i', self.url,
            '-f', 'image2pipe',
            '-pix_fmt', 'bgr24',
            '-vcodec', 'rawvideo',
            '-s', f'{self.width}x{self.height}',
            '-'
        ]
        self.process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10**8
        )
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        frame_size = self.width * self.height * 3
        while self.running and self.process and self.process.poll() is None:
            raw = self.process.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
            with self.lock:
                self.buf.append(frame)

    def read(self):
        with self.lock:
            if self.buf:
                return True, self.buf[-1].copy()
            return False, None

    def release(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.process:
            self.process.kill()
            self.process.wait()

    def isOpened(self):
        return self.process is not None and self.process.poll() is None


def open_source(source, width=1280, height=720):
    if source.lower().startswith('rtsp://') or source.lower().startswith('rtsps://'):
        print(f'[INFO] Using FFmpeg for RTSP stream: {source}')
        cap = FFmpegCapture(source, width, height)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open RTSP stream: {source}')
        return cap
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open source: {source}')
    return cap


def draw_label(frame, text, x1, y1, color):
    (tw, th), bl = cv2.getTextSize(text, FONT, 0.6, 2)
    pad = 4
    cv2.rectangle(frame,
                  (x1, y1 - th - bl - pad * 2),
                  (x1 + tw + pad * 2, y1),
                  color, -1)
    cv2.putText(frame, text,
                (x1 + pad, y1 - bl - pad),
                FONT, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


def build_sidebar(log_entries, h):
    panel = np.zeros((h, SIDEBAR_W, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)
    cv2.putText(panel, 'DETECTED PLATES', (10, 30),
                FONT, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(panel, (0, 38), (SIDEBAR_W, 38), (80, 80, 80), 1)

    row_h    = 68
    max_rows = (h - 50) // row_h

    for i, entry in enumerate(reversed(log_entries[-max_rows:])):
        y   = 50 + i * row_h
        col = (0, 220, 80) if entry['valid'] else (0, 140, 255)
        cv2.putText(panel, entry['plate'], (10, y + 22),
                    FONT, 0.75, col, 2, cv2.LINE_AA)
        meta = f"Conf: {entry['conf']:.2f}   {entry['time']}"
        cv2.putText(panel, meta, (10, y + 44),
                    FONT, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
        tag     = 'VALID' if entry['valid'] else 'CHECK'
        tag_col = (0, 200, 60) if entry['valid'] else (0, 120, 220)
        cv2.putText(panel, tag, (10, y + 62),
                    FONT, 0.38, tag_col, 1, cv2.LINE_AA)
        cv2.line(panel, (0, y + row_h - 2), (SIDEBAR_W, y + row_h - 2),
                 (55, 55, 55), 1)
    return panel


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',   default='0')
    parser.add_argument('--conf',     type=float, default=0.5)
    parser.add_argument('--ocr-conf', type=float, default=0.7)
    parser.add_argument('--no-yolo',  action='store_true')
    parser.add_argument('--no-track', action='store_true')
    parser.add_argument('--track-iou', type=float, default=0.3)
    parser.add_argument('--width',    type=int, default=1280)
    parser.add_argument('--height',   type=int, default=720)
    args = parser.parse_args()

    # ── Load models ───────────────────────────────────────────────────────
    ocr  = OCRBackend()
    yolo = None
    if not args.no_yolo:
        print(f'[INFO] Loading YOLO: {YOLO_MODEL_PATH}')
        yolo = YOLO(YOLO_MODEL_PATH)
        print('[INFO] YOLO loaded.')

    # ── Tracker ───────────────────────────────────────────────────────────
    tracker = None if args.no_track else PlateTracker(iou_threshold=args.track_iou)

    # ── Window ────────────────────────────────────────────────────────────
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, args.width + SIDEBAR_W, args.height)

    cap         = open_source(args.source, args.width, args.height)
    seen_plates = {}
    log_entries = []
    DEDUP_SEC   = 5
    frame_count = 0
    fps_timer   = time.time()
    fps_display = 0.0

    print(f'\n[INFO] Window open. Press Q or ESC to quit.\n')

    while True:
        ret, frame = cap.read()
        if not ret:
            print('[WARN] Frame grab failed. Reconnecting...')
            time.sleep(2)
            cap = open_source(args.source, args.width, args.height)
            continue

        frame_count += 1
        now = time.time()

        if frame_count % 30 == 0:
            elapsed     = now - fps_timer
            fps_display = 30 / elapsed if elapsed > 0 else 0
            fps_timer   = now

        display = cv2.resize(frame, (args.width, args.height))

        # ── Detect ────────────────────────────────────────────────────────
        crops_coords = []
        if yolo is None:
            crops_coords.append((display.copy(), 0, 0, args.width, args.height))
        else:
            raw_boxes = []
            for r in yolo(display, conf=args.conf, verbose=False):
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    raw_boxes.append((x1, y1, x2, y2, conf))

            if tracker is not None and raw_boxes:
                dets_np = np.array(raw_boxes, dtype=np.float32)
                tracked = tracker.update(dets_np, display.shape[1], display.shape[0])
            else:
                tracked = [None for _ in raw_boxes]

            if tracker is not None and raw_boxes:
                for t in tracked:
                    x1, y1, x2, y2 = int(t.x1), int(t.y1), int(t.x2), int(t.y2)
                    pad = 4
                    cx1 = max(0, x1 - pad)
                    cy1 = max(0, y1 - pad)
                    cx2 = min(display.shape[1], x2 + pad)
                    cy2 = min(display.shape[0], y2 + pad)
                    crop = display[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        crops_coords.append((crop, x1, y1, x2, y2, t.id, t.confidence))
            elif raw_boxes:
                for x1, y1, x2, y2, conf in raw_boxes:
                    pad = 4
                    cx1 = max(0, x1 - pad)
                    cy1 = max(0, y1 - pad)
                    cx2 = min(display.shape[1], x2 + pad)
                    cy2 = min(display.shape[0], y2 + pad)
                    crop = display[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        crops_coords.append((crop, x1, y1, x2, y2, None, conf))

        # ── OCR ───────────────────────────────────────────────────────────
        for crop, x1, y1, x2, y2, track_id, detect_conf in crops_coords:
            try:
                for text, conf in ocr.run(crop):
                    text = text.replace('_', '').strip().upper()
                    if not text:
                        continue

                    text, is_valid = validate_plate(text)

                    color = BOX_VALID if (is_valid and conf >= args.ocr_conf) \
                            else BOX_CHECK if conf >= args.ocr_conf \
                            else BOX_LOW

                    label = f'{text}  {conf:.2f}'
                    if track_id is not None:
                        label = f'#{track_id} {label}'
                    if yolo is not None:
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

                    draw_label(display, label, x1, y1, color)

                    if conf >= args.ocr_conf:
                        if now - seen_plates.get(text, 0) >= DEDUP_SEC:
                            seen_plates[text] = now
                            log_entries.append({
                                'plate': text,
                                'conf':  conf,
                                'valid': is_valid,
                                'time':  time.strftime('%H:%M:%S'),
                            })
                            tag = '✅ VALID' if is_valid else '⚠️  CHECK'
                            print(f'[{time.strftime("%H:%M:%S")}]  '
                                  f'Plate: {text:<12}  Conf: {conf:.2f}  '
                                  f'{tag}  [{ocr.mode}]')
            except Exception as e:
                pass

        # ── HUD ───────────────────────────────────────────────────────────
        cv2.putText(display, f'FPS: {fps_display:.1f}',
                    (10, 28), FONT, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(display, f'Plates: {len(seen_plates)}',
                    (10, 56), FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(display, f'OCR: [{ocr.mode}]',
                    (10, 80), FONT, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(display, 'Q/ESC to quit',
                    (args.width - 160, 28), FONT, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

        sidebar  = build_sidebar(log_entries, args.height)
        combined = np.hstack([display, sidebar])
        cv2.imshow(WINDOW_NAME, combined)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f'\n{"─"*60}')
    print(f'[INFO] Frames: {frame_count}  |  Unique plates: {len(seen_plates)}')
    if seen_plates:
        print('[INFO] All plates this session:')
        for p in sorted(seen_plates):
            print(f'       {p}')
    print('[INFO] Done.')


if __name__ == '__main__':
    main()