import cv2
import argparse
import time
import os
import subprocess
import threading
import shutil
import numpy as np
from datetime import datetime
from urllib.parse import urlparse
from ultralytics import YOLO
from tracker.plate_tracker import PlateTracker

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CUSTOM_KERAS_PATH = 'best.keras'
PLATE_CONFIG      = 'plate_config.yaml'
YOLO_MODEL_PATH   = 'license_plate.pt'

# Custom model specs
MODEL_INPUT_H  = 64
MODEL_INPUT_W  = 128
MODEL_INPUT_CH = 3      # RGB
MODEL_SEQ_LEN  = 10     # character slots
MODEL_VOCAB    = 37     # 26 letters + 10 digits + 1 blank

# Vocabulary: digits + uppercase letters (standard fast_plate_ocr order)
VOCAB = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['_']   # 37 chars

# ─────────────────────────────────────────────
# DISPLAY CONFIG
# ─────────────────────────────────────────────
WINDOW_NAME     = 'Indian License Plate Recognizer'
BOX_COLOR       = (0, 255, 0)
FONT            = cv2.FONT_HERSHEY_SIMPLEX
SIDEBAR_W       = 320


# ─────────────────────────────────────────────
# OCR BACKEND
# ─────────────────────────────────────────────
class OCRBackend:
    def __init__(self):
        self.mode     = None
        self.model    = None

        if not os.path.isfile(CUSTOM_KERAS_PATH):
            raise FileNotFoundError(
                f'{CUSTOM_KERAS_PATH} not found — this script uses only the '
                f'custom model (no fallback).'
            )

        self._load_custom()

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
            raise RuntimeError(
                f'Custom model load failed: {e}\n'
                f'This script uses only best.keras (no fallback).'
            ) from e

    # ── Unified inference (custom model only) ─────────────────────────────
    def run(self, crop):
        """Return list of (text, conf, source) from the custom model only."""
        return self._run_custom(crop)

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
        return [(text, mean_conf, 'custom')]


# ─────────────────────────────────────────────
# ONVIF SHUTTER CONTROL
# ─────────────────────────────────────────────
class OnvifShutter:
    def __init__(self, ip, port, user, password, shutter_speed):
        self.shutter_speed = shutter_speed
        self.device = None
        self.imaging = None
        self.video_source_token = None
        try:
            from onvif import ONVIFCamera
            self.device = ONVIFCamera(ip, port, user, password)
            self.imaging = self.device.create_imaging_service()
            self.media = self.device.create_media_service()
            profiles = self.media.GetProfiles()
            if not profiles:
                print('[ONVIF] No media profiles found')
                return
            token = profiles[0].VideoSourceConfiguration.SourceToken
            self.video_source_token = str(token)
            ok = self._set()
            if ok:
                print(f'[ONVIF] Shutter set to 1/{1/shutter_speed:.0f}s')
            else:
                print(f'[ONVIF] Shutter control not available on this camera')
        except Exception as e:
            print(f'[ONVIF] Init failed: {e}')

    def _set(self):
        if not self.imaging or not self.video_source_token:
            return False
        try:
            settings = self.imaging.GetImagingSettings({'VideoSourceToken': self.video_source_token})
            if settings.Exposure is None:
                expose = self.imaging.zeep_client.get_type(
                    '{http://www.onvif.org/ver10/schema}Exposure')()
                expose.Mode = 'MANUAL'
                expose.ExposureTime = self.shutter_speed
                settings.Exposure = expose
            else:
                settings.Exposure.Mode = 'MANUAL'
                settings.Exposure.ExposureTime = self.shutter_speed
            self.imaging.SetImagingSettings({
                'VideoSourceToken': self.video_source_token,
                'ImagingSettings': settings,
                'ForcePersistence': True
            })
            return True
        except Exception as e:
            print(f'[ONVIF] Set shutter failed: {e}')
            return False

    def close(self):
        pass


# ─────────────────────────────────────────────
# FFMPEG RTSP CAPTURE
# ─────────────────────────────────────────────
class FFmpegCapture:
    def __init__(self, url, width=1280, height=720):
        self.url = url
        self.width = width
        self.height = height
        self.process = None
        self.latest_frame = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.first_frame = threading.Event()
        self._start()

    def _start(self):
        cmd = [
            'ffmpeg',
            '-rtsp_transport', 'tcp',
            '-re',
            '-analyzeduration', '500000',
            '-probesize', '500000',
            '-i', self.url,
            '-f', 'image2pipe',
            '-pix_fmt', 'bgr24',
            '-vcodec', 'rawvideo',
            '-vf', f'scale={self.width}:{self.height}',
            '-loglevel', 'warning',
            '-'
        ]
        self.process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8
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
                if self.latest_frame is None:
                    self.first_frame.set()
                self.latest_frame = frame

        if self.process and self.process.poll() is not None:
            err = self.process.stderr.read().decode(errors='replace')[:2000]
            if err.strip():
                print(f'[FFMPEG STDERR] {err.strip()}')

    def read(self):
        with self.lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def isOpened(self):
        ok = self.first_frame.wait(timeout=30) and self.running
        if not ok and self.process and self.process.poll() is not None:
            err = self.process.stderr.read().decode(errors='replace')[:2000]
            if err.strip():
                print(f'[FFMPEG STDERR] {err.strip()}')
        return ok

    def release(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.process:
            self.process.kill()
            self.process.wait()


def open_source(source, width=1280, height=720):
    if source.lower().startswith('rtsp://') or source.lower().startswith('rtsps://'):
        if shutil.which('ffmpeg'):
            print(f'[INFO] Using FFmpeg for RTSP stream: {source}')
            cap = FFmpegCapture(source, width, height)
            if cap.isOpened():
                return cap
            cap.release()
            print('[WARN] FFmpeg failed — falling back to OpenCV for RTSP')
        else:
            print('[INFO] FFmpeg not found — using OpenCV for RTSP (less stable)')
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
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


def save_crop(full_frame, crop, text, out_dir='images'):
    os.makedirs(out_dir, exist_ok=True)

    col_w = 360

    # Full frame row
    ff_h, ff_w = full_frame.shape[:2]
    scale = min(col_w / ff_w, 240 / ff_h)
    nw, nh = int(ff_w * scale), int(ff_h * scale)
    full_small = cv2.resize(full_frame, (nw, nh))
    full_row = np.zeros((240, col_w, 3), dtype=np.uint8)
    xoff = (col_w - nw) // 2
    yoff = (240 - nh) // 2
    full_row[yoff:yoff+nh, xoff:xoff+nw] = full_small

    # Crop row
    ch, cw = crop.shape[:2]
    scale = min(col_w / cw, 120 / ch)
    nw, nh = int(cw * scale), int(ch * scale)
    crop_small = cv2.resize(crop, (nw, nh))
    crop_row = np.zeros((120, col_w, 3), dtype=np.uint8)
    xoff = (col_w - nw) // 2
    yoff = (120 - nh) // 2
    crop_row[yoff:yoff+nh, xoff:xoff+nw] = crop_small

    # Stack vertically
    collage = np.vstack([full_row, crop_row])

    # Border
    collage = cv2.copyMakeBorder(collage, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(60, 60, 60))

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    clean = ''.join(c for c in text if c.isalnum()) or 'plate'
    filename = f'{ts}_{clean}.jpg'
    cv2.imwrite(os.path.join(out_dir, filename), collage, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f'[SAVED] {os.path.join(out_dir, filename)}')


def build_sidebar(log_entries, h):
    panel = np.zeros((h, SIDEBAR_W, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)
    cv2.putText(panel, 'DETECTED PLATES (RAW OCR)', (10, 30),
                FONT, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(panel, (0, 38), (SIDEBAR_W, 38), (80, 80, 80), 1)

    row_h    = 68
    max_rows = (h - 50) // row_h

    for i, entry in enumerate(reversed(log_entries[-max_rows:])):
        y = 50 + i * row_h
        cv2.putText(panel, entry['plate'], (10, y + 22),
                    FONT, 0.75, (0, 220, 80), 2, cv2.LINE_AA)
        meta = f"Conf: {entry['conf']:.2f}   {entry['time']}"
        cv2.putText(panel, meta, (10, y + 44),
                    FONT, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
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
    parser.add_argument('--skip', type=int, default=3)
    parser.add_argument('--deblur', type=float, default=0.0, nargs='?', const=1.0,
                        help='Deblur strength 0-2 (default 0 = disabled, degrades OCR on blurry footage)')
    parser.add_argument('--onvif-ip', default=None)
    parser.add_argument('--onvif-user', default='admin')
    parser.add_argument('--onvif-pass', default='admin')
    parser.add_argument('--onvif-port', type=int, default=80)
    parser.add_argument('--shutter', type=float, default=0.000125,
                        help='Shutter speed in seconds (default 0.000125 = 1/8000s). Requires --onvif-ip or RTSP source')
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

    # ── ONVIF shutter ──────────────────────────────────────────────────
    onvif = None
    is_rtsp = args.source.lower().startswith('rtsp://') or args.source.lower().startswith('rtsps://')
    if is_rtsp:
        onvif_ip = args.onvif_ip or urlparse(args.source).hostname
        onvif = OnvifShutter(onvif_ip, args.onvif_port, args.onvif_user,
                              args.onvif_pass, args.shutter)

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

        do_process = (frame_count % args.skip == 0)

        # ── Detect (every Nth frame) ─────────────────────────────
        raw_boxes = []
        if do_process:
            if yolo is not None:
                for r in yolo(display, conf=args.conf, verbose=False):
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        raw_boxes.append((x1, y1, x2, y2, conf))

        # ── Track (every frame — predicts on skip, updates on process)
        active_tracks = []
        if tracker is not None:
            if do_process and raw_boxes:
                dets_np = np.array(raw_boxes, dtype=np.float32)
                active_tracks = tracker.update(dets_np, display.shape[1], display.shape[0])
            else:
                active_tracks = tracker.update(np.empty((0, 5), dtype=np.float32),
                                               display.shape[1], display.shape[0])

        # ── Build crops + run OCR (process frames only) ──────────
        if do_process:
            if yolo is None:
                crops_coords = [(display.copy(), 0, 0, args.width, args.height, None, 1.0)]
            elif tracker is not None:
                crops_coords = []
                for t in active_tracks:
                    x1, y1, x2, y2 = int(t.x1), int(t.y1), int(t.x2), int(t.y2)
                    pad = 4
                    cx1 = max(0, x1 - pad)
                    cy1 = max(0, y1 - pad)
                    cx2 = min(display.shape[1], x2 + pad)
                    cy2 = min(display.shape[0], y2 + pad)
                    crop = display[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        crops_coords.append((crop, x1, y1, x2, y2, t.id, t.confidence))
            else:
                crops_coords = []
                for x1, y1, x2, y2, conf in raw_boxes:
                    pad = 4
                    cx1 = max(0, x1 - pad)
                    cy1 = max(0, y1 - pad)
                    cx2 = min(display.shape[1], x2 + pad)
                    cy2 = min(display.shape[0], y2 + pad)
                    crop = display[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        crops_coords.append((crop, x1, y1, x2, y2, None, conf))

            # ── OCR (raw output, NO validation, NO L2D/D2L correction) ──
            for crop, x1, y1, x2, y2, track_id, detect_conf in crops_coords:
                try:
                    ocr_input = crop
                    if args.deblur > 0:
                        gray = cv2.cvtColor(ocr_input, cv2.COLOR_BGR2GRAY)
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
                        enhanced = clahe.apply(gray)
                        blur = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
                        sharp = cv2.addWeighted(enhanced, 1.0 + 0.6 * args.deblur,
                                                blur, -0.6 * args.deblur, 0)
                        kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]],
                                          dtype=np.float32)
                        sharp = cv2.filter2D(sharp, -1, kernel)
                        ocr_input = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

                    results = ocr.run(ocr_input)

                    for text, conf, src in results:
                        text = text.replace('_', '').strip().upper()
                        if not text:
                            continue

                        # Raw OCR — printed exactly as recognized, NO validation
                        color = BOX_COLOR if conf >= args.ocr_conf else (0, 0, 255)
                        label = f'{text}  {conf:.2f}'
                        if track_id is not None:
                            label = f'#{track_id} {label}'

                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                        draw_label(display, label, x1, y1, color)

                        if conf >= args.ocr_conf:
                            if now - seen_plates.get(text, 0) >= DEDUP_SEC:
                                seen_plates[text] = now
                                log_entries.append({
                                    'plate': text,
                                    'conf':  conf,
                                    'time':  time.strftime('%H:%M:%S'),
                                })
                                save_crop(display, crop, text)
                                print(f'[{time.strftime("%H:%M:%S")}]  '
                                      f'Plate: {text:<12}  Conf: {conf:.2f}  '
                                      f'[{ocr.mode}]')
                except Exception as e:
                    print(f'[OCR ERROR] {e}')

        # ── Draw predicted track boxes (every frame) ────────────
        if yolo is not None and tracker is not None:
            for t in active_tracks:
                x1, y1, x2, y2 = int(t.x1), int(t.y1), int(t.x2), int(t.y2)
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 165, 255), 1)
                cv2.putText(display, f'#{t.id}', (x1, y1 - 6),
                            FONT, 0.4, (0, 165, 255), 1, cv2.LINE_AA)

        # ── HUD ───────────────────────────────────────────────────────────
        cv2.putText(display, f'FPS: {fps_display:.1f}',
                    (10, 28), FONT, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(display, f'Plates: {len(seen_plates)}',
                    (10, 56), FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(display, f'OCR: [best.keras] (raw, no validation)',
                    (10, 80), FONT, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        if onvif and onvif.shutter_speed:
            ss_text = f'Shutter: 1/{1/onvif.shutter_speed:.0f}s'
            cv2.putText(display, ss_text,
                        (10, 104), FONT, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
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