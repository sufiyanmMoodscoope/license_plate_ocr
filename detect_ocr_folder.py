#!/usr/bin/env python
"""Process a folder of license plate images: OCR each one, save the annotated
result (box + recognized text) to an output folder.
RAW OCR output only — no validation, no L2D/D2L correction."""

import os
import sys
import argparse
import csv
import cv2
import numpy as np
from ultralytics import YOLO

from detect_ocr import OCRBackend

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def deblur_strength(img, strength):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
    sharp = cv2.addWeighted(enhanced, 1.0 + 0.6 * strength,
                            blur, -0.6 * strength, 0)
    kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]],
                      dtype=np.float32)
    sharp = cv2.filter2D(sharp, -1, kernel)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def unique_path(dir_path, name):
    base, ext = os.path.splitext(name)
    out = os.path.join(dir_path, name)
    n = 1
    while os.path.exists(out):
        out = os.path.join(dir_path, f'{base}_{n}{ext}')
        n += 1
    return out


def draw_label(img, text, x1, y1, x2, y2, color):
    """Draw a text label box that always fits inside the image: shrinks the
    font to fit the width and flips below the box when there is no room above."""
    h, w = img.shape[:2]
    font   = cv2.FONT_HERSHEY_SIMPLEX
    scale  = 0.5
    thick  = 2
    max_w  = w - 12
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    while tw > max_w and scale > 0.2:
        scale -= 0.05
        thick = 1
        (tw, th), bl = cv2.getTextSize(text, font, scale, thick)

    x = min(max(2, x1), max(2, w - tw - 10))

    if y1 - th - bl - 12 >= 2:          # room above the box
        box_y1 = y1 - th - bl - 12
        box_y2 = y1 - 2
        text_y = box_y2 - bl - 5
    else:                               # room below the box
        box_y1 = y2 + 2
        box_y2 = min(y2 + th + bl + 12, h - 2)
        text_y = box_y2 - bl - 5

    cv2.rectangle(img, (x, box_y1), (x + tw + 8, box_y2), color, -1)
    cv2.putText(img, text, (x + 4, text_y), font, scale, (0, 0, 0), thick,
                cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  default='images',
                        help='Folder with plate images (default: images)')
    parser.add_argument('--output', default='processed_ocr_images',
                        help='Folder for annotated results (default: processed_ocr_images)')
    parser.add_argument('--yolo', default='license_plate.pt',
                        help='YOLO model path for auto-cropping plates; pass "none" to skip')
    parser.add_argument('--deblur', type=float, default=0.0,
                        help='Deblur strength 0-2 (default 0 = disabled)')
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        print(f'[ERROR] Input folder not found: {args.input}')
        sys.exit(1)
    os.makedirs(args.output, exist_ok=True)

    ocr = OCRBackend()
    yolo = None
    if args.yolo.lower() != 'none' and os.path.isfile(args.yolo):
        print(f'[INFO] Loading YOLO: {args.yolo}')
        yolo = YOLO(args.yolo)
    else:
        print('[INFO] YOLO disabled — OCR will run on the full image')

    images = sorted(p for p in os.listdir(args.input) if p.lower().endswith(IMG_EXTS))
    if not images:
        print(f'[ERROR] No images found in {args.input}')
        sys.exit(1)
    print(f'[INFO] Found {len(images)} image(s)')

    rows = []
    for name in images:
        path = os.path.join(args.input, name)
        img = cv2.imread(path)
        if img is None:
            print(f'[SKIP] Cannot read: {name}')
            continue

        # ── Locate plates ────────────────────────────────────────────
        boxes = []
        if yolo is not None:
            for r in yolo(img, conf=0.3, verbose=False):
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    boxes.append((x1, y1, x2, y2))

        if boxes:
            crops = []
            for x1, y1, x2, y2 in boxes:
                pad = 4
                cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                cx2, cy2 = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
                crop = img[cy1:cy2, cx1:cx2]
                if crop.size > 0:
                    crops.append((crop, (x1, y1, x2, y2)))
        else:
            crops = [(img.copy(), (0, 0, img.shape[1], img.shape[0]))]

        # ── OCR each crop (raw, NO validation) ───────────────────────
        results = []
        for crop, (x1, y1, x2, y2) in crops:
            inp = deblur_strength(crop, args.deblur) if args.deblur > 0 else crop
            for text, conf, src in ocr.run(inp):
                text = text.replace('_', '').strip().upper()
                if not text:
                    continue
                results.append((text, conf, src, (x1, y1, x2, y2)))

        # ── Annotate original ────────────────────────────────────────
        TOP_PADDING = 40          # extra space above image for labels
        font = cv2.FONT_HERSHEY_SIMPLEX

        # If even the smallest font can't fit a label, widen the canvas
        min_w = 0
        for text, conf, src, box in results:
            label = f'{text}  {conf:.2f}'
            (tw, _), _ = cv2.getTextSize(label, font, 0.25, 1)
            min_w = max(min_w, tw + 25)
        right_pad = max(0, min_w - img.shape[1])

        canvas = cv2.copyMakeBorder(
            img,
            TOP_PADDING,   # top
            0,             # bottom
            0,             # left
            right_pad,     # right (extra space for long labels on tiny images)
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255)   # white background
        )

        max_w = canvas.shape[1] - 20

        for idx, (text, conf, src, (x1, y1, x2, y2)) in enumerate(results):
            color = (0, 230, 80) if conf >= 0.7 else (0, 0, 255)

            # Shift box because image moved down
            y1 += TOP_PADDING
            y2 += TOP_PADDING

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            label = f"{text}  {conf:.2f}  [{src}]"

            # Shrink font until the full label fits inside the canvas width
            scale, thickness = 0.8, 2
            (tw, th), bl = cv2.getTextSize(label, font, scale, thickness)
            while tw + 15 > max_w and scale > 0.25:
                scale -= 0.05
                thickness = 1
                (tw, th), bl = cv2.getTextSize(label, font, scale, thickness)

            # Stack labels vertically if multiple plates in one image
            band_y1 = 5 + idx * (th + bl + 8)
            band_y2 = min(band_y1 + th + bl + 8, TOP_PADDING - 3)

            cv2.rectangle(
                canvas,
                (5, band_y1),
                (tw + 15, band_y2),
                color,
                -1,
            )

            cv2.putText(
                canvas,
                label,
                (10, band_y2 - bl - 4),
                font,
                scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA,
            )

        annotated = canvas

        # ── Save ─────────────────────────────────────────────────────
        best = max(results, key=lambda r: r[1]) if results else None
        if best:
            clean = ''.join(c for c in best[0] if c.isalnum())
            out_name = f'{os.path.splitext(name)[0]}_{clean}.jpg'
        else:
            out_name = f'{os.path.splitext(name)[0]}_NONE.jpg'
        out_path = unique_path(args.output, out_name)
        cv2.imwrite(out_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if best:
            text, conf, src, _ = best
            print(f'{name:<32} -> {text:<12} conf={conf:.3f} [{src}]  -> {os.path.basename(out_path)}')
        else:
            print(f'{name:<32} -> NO TEXT')
        rows.append((name, best[0] if best else '',
                     f'{best[1]:.3f}' if best else '',
                     best[3] if best else ''))

    with open(os.path.join(args.output, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['original', 'recognized', 'confidence', 'source'])
        for r in rows:
            w.writerow(r)

    print(f'\n[INFO] Done: {len(rows)} image(s) -> {args.output}')
    print(f'[INFO] Results also saved to {os.path.join(args.output, "summary.csv")}')


if __name__ == '__main__':
    main()