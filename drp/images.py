"""Image normalization, manifest handling, and the six image traits."""

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGE_SIZE = 224
TRAITS = ("area", "perimeter", "solidity", "circularity", "mean_green", "rg_ratio")
KEY = ("cultivar", "plant_id", "date")
STAGES = dict(zip(("3-15", "3-20", "3-25", "3-30", "4-4", "4-9"),
                  ("D19", "D24", "D29", "D34", "D39", "D44")))


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def normalize_crop(rgb):
    mask = (rgb.max(axis=2) > 5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("No plant foreground after mask cleanup")
    points = np.column_stack((xs, ys)).astype(np.float32)
    (cx, cy), radius = cv2.minEnclosingCircle(points)
    if radius < 10:
        raise ValueError("Plant foreground is too small for normalization")
    half = max(int(np.ceil(1.15 * radius)), IMAGE_SIZE // 2)
    x, y = int(round(cx)), int(round(cy))
    left, top, right, bottom = x - half, y - half, x + half, y + half
    h, w = rgb.shape[:2]
    crop = rgb[max(0, top):min(h, bottom), max(0, left):min(w, right)]
    crop = cv2.copyMakeBorder(crop, max(0, -top), max(0, bottom - h), max(0, -left),
                              max(0, right - w), cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)


def input_image(path, already_normalized):
    rgb = read_rgb(path)
    if already_normalized:
        if rgb.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"Expected a 224 × 224 RGB image: {path}")
        return Image.fromarray(rgb)
    try:
        return Image.fromarray(normalize_crop(rgb))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def normalize_tensor():
    from torchvision.transforms import Compose, Normalize, ToTensor

    return Compose([ToTensor(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def compute_tips(rgb):
    if rgb.shape != (1000, 1000, 3):
        raise ValueError("The revised TIP protocol requires a 1000 × 1000 segmented RGB image")
    _, mask = cv2.threshold(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 1, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels < 2:
        raise ValueError("No plant foreground for TIP measurement")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    foreground = labels == largest
    area = int(foreground.sum())
    mean_red = float(rgb[:, :, 0][foreground].astype(np.float32).mean())
    mean_green = float(rgb[:, :, 1][foreground].astype(np.float32).mean())
    contours, _ = cv2.findContours(foreground.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, True))
    hull = float(cv2.contourArea(cv2.convexHull(contour)))
    if hull <= 0 or perimeter <= 0:
        raise ValueError("Plant contour is degenerate")
    return dict(zip(TRAITS, (area, perimeter, area / hull, 4.0 * np.pi * area / perimeter ** 2,
                             mean_green, mean_red / (mean_green + 1e-6))))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifest_rows(path, image_root, *, split=None):
    root = image_root.resolve()
    rows = read_csv(path)
    if not rows or not set(KEY + ("image_path",)).issubset(rows[0]):
        raise ValueError("Manifest requires cultivar, plant_id, date, and image_path columns")
    if split:
        rows = [row for row in rows if row.get("split") == split]
        if not rows:
            raise ValueError(f"Manifest contains no rows for split {split}")
    seen = set()
    for row in rows:
        key = tuple(row[field] for field in KEY)
        file = (root / row["image_path"]).resolve()
        if not all(key) or key in seen or not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"Invalid, duplicate, or missing manifest image: {key}, {file}")
        seen.add(key)
        row["file"] = file
    return rows
