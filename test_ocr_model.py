"""
Quick test harness for a fast-plate-ocr .keras checkpoint.

Runs the model on a folder of plate-crop images (or a single image) and
prints predicted text + per-character confidence for each, using the
same PlateOCR class as production (anpr/ocr.py) so results match what
run_pipeline.py would actually produce.

Usage:
    python test_ocr_model.py --model runs/indian_plates_v1/<run_dir>/best.keras \
        --config plate_config.yaml \
        --images path/to/crops_dir

    # single image
    python test_ocr_model.py --model best.keras --config plate_config.yaml \
        --images path/to/one_crop.jpg

    # with ground-truth check (filename = plate text, e.g. MH12AB1234.jpg)
    python test_ocr_model.py --model best.keras --config plate_config.yaml \
        --images path/to/crops_dir --check-filename
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anpr.ocr import PlateOCR

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to .keras checkpoint")
    ap.add_argument("--config", required=True, help="Path to plate_config.yaml")
    ap.add_argument("--images", required=True, help="Image file or directory of crops")
    ap.add_argument("--check-filename", action="store_true",
                     help="Treat filename stem (minus trailing _123 etc) as ground truth and report accuracy")
    args = ap.parse_args()

    print(f"[Test] Loading model: {args.model}")
    t0 = time.time()
    ocr = PlateOCR(args.model, args.config)
    print(f"[Test] Loaded in {time.time() - t0:.2f}s\n")

    img_path = Path(args.images)
    if img_path.is_dir():
        files = sorted(p for p in img_path.iterdir() if p.suffix.lower() in IMG_EXTS)
    else:
        files = [img_path]

    if not files:
        print(f"[Test] No images found at {args.images}")
        return

    correct = 0
    total = 0
    low_conf_count = 0
    LOW_CONF_THRESHOLD = 0.5

    for fp in files:
        img = cv2.imread(str(fp))
        if img is None:
            print(f"  {fp.name}: FAILED TO READ")
            continue

        t0 = time.time()
        cleaned, raw, probs = ocr.read(img)
        dt = (time.time() - t0) * 1000

        avg_conf = float(probs.mean()) if len(probs) else 0.0
        min_conf = float(probs.min()) if len(probs) else 0.0
        flag = " ⚠ LOW CONF" if avg_conf < LOW_CONF_THRESHOLD else ""
        if avg_conf < LOW_CONF_THRESHOLD:
            low_conf_count += 1

        line = f"  {fp.name:30s} -> '{cleaned}' (raw='{raw}') avg_conf={avg_conf:.2f} min_conf={min_conf:.2f} {dt:.0f}ms{flag}"

        if args.check_filename:
            gt = fp.stem.split("_")[0].upper()
            match = cleaned == gt
            correct += int(match)
            total += 1
            line += f" | GT='{gt}' {'✓' if match else '✗'}"

        print(line)

    print(f"\n[Test] {len(files)} images tested")
    print(f"[Test] {low_conf_count} images below confidence threshold {LOW_CONF_THRESHOLD} "
          f"({100 * low_conf_count / len(files):.1f}%) — a healthy model should rarely hit this")
    if args.check_filename and total:
        print(f"[Test] Exact-match accuracy: {correct}/{total} ({100 * correct / total:.1f}%)")


if __name__ == "__main__":
    main()