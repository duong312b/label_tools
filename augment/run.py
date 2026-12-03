#!/usr/bin/env python3
"""Offline augmentation for YOLO datasets.

Usage:
    python3 augment/run.py --config augment/config.json --folder ./dataset

Every image found under --folder is kept, and one new image is written next to
it for each enabled augment type, named <stem>_<type><ext>
(e.g. img001.jpg -> img001_flip_h.jpg). A matching YOLO label file is written
to the corresponding labels folder (flipped for flip types, copied for the
others).

Augment types:
    flip_h           horizontal flip           (labels flipped)
    flip_v           vertical flip             (labels flipped)
    brightness_up    brighter image            (labels copied)
    brightness_down  darker image              (labels copied)
    sunny            warm tint + sun glare     (labels copied)
    rain             rain streaks              (labels copied)
    fog              haze                      (labels copied)
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import cv2
    import numpy as np
    from tqdm import tqdm
except ImportError as e:
    sys.exit(f"Missing dependency ({e.name}): pip install -r requirements.txt")

SCRIPT_DIR = Path(__file__).resolve().parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULT_PARAMS = {
    "brightness_up": {"factor": 1.3},
    "brightness_down": {"factor": 0.7},
    "sunny": {"intensity": 0.6},
    "rain": {"drops": 1500, "length": 20, "angle": -10},
    "fog": {"intensity": 0.5},
}


# --------------------------------------------------------------------------- #
# Image augmentations: (img, rng, **params) -> img
# --------------------------------------------------------------------------- #
def aug_flip_h(img, rng):
    return cv2.flip(img, 1)


def aug_flip_v(img, rng):
    return cv2.flip(img, 0)


def _brightness(img, factor):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 2] = np.clip(hsv[..., 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def aug_brightness_up(img, rng, factor=1.3):
    return _brightness(img, factor)


def aug_brightness_down(img, rng, factor=0.7):
    return _brightness(img, factor)


def aug_sunny(img, rng, intensity=0.6):
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    # Warm tint, a little brighter and more contrast
    out[..., 0] *= 1 - 0.10 * intensity  # B
    out[..., 2] *= 1 + 0.10 * intensity  # R
    out = (out - 128) * (1 + 0.15 * intensity) + 128 + 20 * intensity

    # Sun glare: radial glow from a random point near the top
    cx = rng.uniform(0.1, 0.9) * w
    cy = rng.uniform(0.0, 0.3) * h
    radius = max(h, w) * rng.uniform(0.3, 0.6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (radius ** 2)
    glow = (np.exp(-dist2 * 2.5) * intensity)[..., None]
    sun_color = np.array([200, 240, 255], np.float32)  # BGR, warm white
    out = out * (1 - glow) + sun_color * glow

    return np.clip(out, 0, 255).astype(np.uint8)


def aug_rain(img, rng, drops=1500, length=20, angle=-10):
    h, w = img.shape[:2]
    scale = max(h, w) / 640.0
    n = int(drops * (h * w) / (640 * 640))
    layer = np.zeros((h, w), np.float32)

    rad = np.deg2rad(angle)
    dx, dy = np.sin(rad), np.cos(rad)
    xs = rng.uniform(0, w, n)
    ys = rng.uniform(0, h, n)
    lens = length * scale * rng.uniform(0.5, 1.0, n)
    vals = rng.uniform(0.5, 1.0, n)
    thick = max(1, int(round(scale)))
    for x, y, ln, v in zip(xs, ys, lens, vals):
        cv2.line(layer, (int(x), int(y)), (int(x + dx * ln), int(y + dy * ln)), float(v), thick)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)[..., None] * 0.6

    # Rainy scene: slightly blurred, darker, less saturated
    base = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None]
    base = (base * 0.7 + gray * 0.3) * 0.85
    out = base * (1 - layer) + 220 * layer
    return np.clip(out, 0, 255).astype(np.uint8)


def aug_fog(img, rng, intensity=0.5):
    h, w = img.shape[:2]
    # Low-frequency noise for uneven haze, denser toward the top
    noise = rng.random((6, 6)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)
    grad = np.linspace(1.0, 0.6, h, dtype=np.float32)[:, None]
    density = np.clip(intensity * (0.5 + 0.5 * noise) * grad, 0, 0.95)[..., None]

    k = max(3, int(min(h, w) * 0.01) | 1)
    base = cv2.GaussianBlur(img, (k, k), 0).astype(np.float32)
    out = base * (1 - density) + 225 * density
    return np.clip(out, 0, 255).astype(np.uint8)


AUGMENTS = {
    "flip_h": aug_flip_h,
    "flip_v": aug_flip_v,
    "brightness_up": aug_brightness_up,
    "brightness_down": aug_brightness_down,
    "sunny": aug_sunny,
    "rain": aug_rain,
    "fog": aug_fog,
}


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def transform_label(text, aug):
    """Return label text for the augmented image.

    Flips change coordinates; every other type keeps the label as is.
    Supports boxes (cls x y w h) and polygons (cls x1 y1 x2 y2 ...).
    """
    if aug not in ("flip_h", "flip_v"):
        return text
    axis = 0 if aug == "flip_h" else 1  # 0: x values, 1: y values
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            out.append(line)
            continue
        cls, coords = parts[0], [float(v) for v in parts[1:]]
        if len(coords) == 4:  # box: only the center moves
            coords[axis] = 1.0 - coords[axis]
        else:  # polygon: every point moves
            for i in range(axis, len(coords), 2):
                coords[i] = 1.0 - coords[i]
        out.append(" ".join([cls] + [f"{v:.6f}" for v in coords]))
    return "\n".join(out) + ("\n" if out else "")


def label_path_for(img_path):
    """dataset/train/images/a.jpg -> dataset/train/labels/a.txt.

    Falls back to a .txt next to the image if there is no "images" folder.
    """
    parts = list(img_path.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img_path.with_suffix(".txt")


# --------------------------------------------------------------------------- #
# IO (works with non-ASCII paths)
# --------------------------------------------------------------------------- #
def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img):
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    enabled_map = cfg.get("augment", {})
    unknown = set(enabled_map) - set(AUGMENTS)
    if unknown:
        sys.exit(f"Unknown augment types in config: {sorted(unknown)}. Valid: {list(AUGMENTS)}")
    enabled = [t for t in AUGMENTS if int(enabled_map.get(t, 0)) == 1]
    params = {t: {**DEFAULT_PARAMS.get(t, {}), **cfg.get("params", {}).get(t, {})} for t in AUGMENTS}
    return enabled, params


def find_images(folder):
    suffixes = tuple(f"_{t}" for t in AUGMENTS)
    images = []
    for p in folder.rglob("*"):
        if p.suffix.lower() not in IMG_EXTS or not p.is_file():
            continue
        if "labels" in p.relative_to(folder).parts:
            continue
        if p.stem.endswith(suffixes):  # already an augmented image
            continue
        images.append(p)
    return sorted(images)


def process(img_path, enabled, params, rng, overwrite):
    """Augment one image. Returns (written, skipped, no_label, error)."""
    stats = {"written": 0, "skipped": 0, "no_label": 0, "error": None}
    targets = [(t, img_path.with_name(f"{img_path.stem}_{t}{img_path.suffix}")) for t in enabled]
    if not overwrite:
        stats["skipped"] = sum(1 for _, p in targets if p.exists())
        targets = [(t, p) for t, p in targets if not p.exists()]
    if not targets:
        return stats

    img = imread(img_path)
    if img is None:
        stats["error"] = f"cannot read {img_path}"
        return stats

    src_label = label_path_for(img_path)
    label_text = src_label.read_text(encoding="utf-8") if src_label.is_file() else None
    if label_text is None:
        stats["no_label"] = 1

    for t, out_img in targets:
        imwrite(out_img, AUGMENTS[t](img, rng, **params[t]))
        if label_text is not None:
            out_label = label_path_for(out_img)
            out_label.parent.mkdir(parents=True, exist_ok=True)
            out_label.write_text(transform_label(label_text, t), encoding="utf-8")
        stats["written"] += 1
    return stats


def resolve_path(p):
    path = Path(p)
    if not path.exists() and (SCRIPT_DIR / p).exists():
        return SCRIPT_DIR / p
    return path


def main():
    ap = argparse.ArgumentParser(description="Offline augmentation for YOLO datasets.")
    ap.add_argument("--config", required=True, help="JSON config with augment types (0/1)")
    ap.add_argument("--folder", required=True, help="dataset root (scanned recursively)")
    ap.add_argument("--workers", type=int, default=4, help="parallel threads (default 4)")
    ap.add_argument("--seed", type=int, help="random seed for reproducible results")
    ap.add_argument("--overwrite", action="store_true", help="redo augmented images that already exist")
    args = ap.parse_args()

    config_path = resolve_path(args.config)
    folder = Path(args.folder).resolve()
    if not config_path.is_file():
        sys.exit(f"Config not found: {args.config}")
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")

    enabled, params = load_config(config_path)
    if not enabled:
        sys.exit("No augment type enabled in config.")
    print(f"Enabled: {', '.join(enabled)}")

    images = find_images(folder)
    if not images:
        sys.exit("No images found.")
    print(f"Found {len(images)} images, will create up to {len(images) * len(enabled)} new images")

    total = {"written": 0, "skipped": 0, "no_label": 0}
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = []
        for i, img_path in enumerate(images):
            rng = np.random.default_rng(None if args.seed is None else [args.seed, i])
            futures.append(ex.submit(process, img_path, enabled, params, rng, args.overwrite))
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Augment", unit="img"):
            try:
                s = fut.result()
            except Exception as e:  # keep going on bad files
                errors.append(str(e))
                continue
            for k in total:
                total[k] += s[k]
            if s["error"]:
                errors.append(s["error"])

    print(f"New images written: {total['written']}")
    if total["skipped"]:
        print(f"Already existed (skipped, use --overwrite to redo): {total['skipped']}")
    if total["no_label"]:
        print(f"  [warn] images without a label file (no label written): {total['no_label']}")
    for e in errors:
        print(f"  [error] {e}")
    print("Done.")


if __name__ == "__main__":
    main()
