#!/usr/bin/env python3
"""Make/preview the head mask with additional upper/right motion margin.

Optionally overlay on a saved 1920x1200 rectified LEFT image of the current mount.
"""
import argparse
import json
from pathlib import Path
import numpy as np

POINTS = np.array(
    [
        (1090, 1200),
        (1105, 1080),
        (1180, 1000),
        (1300, 945),
        (1320, 903),
        (1370, 883),
        (1470, 890),
        (1570, 923),
        (1620, 936),
        (1680, 960),
        (1730, 980),
        (1760, 1000),
        (1790, 1026),
        (1810, 1064),
        (1830, 1090),
        (1920, 1160),
        (1920, 1200),
    ],
    dtype=np.int32,
)


def make_mask(width=1920, height=1200, padding=32, extra_top=32, extra_right=32):
    import cv2

    if abs(width / height - 1.6) > 0.002:
        raise ValueError('Expected unchanged rectified image aspect 1.6')
    if not 0 <= padding <= 48:
        raise ValueError('Padding must be 0..48 reference pixels')
    if not 0 <= extra_top <= 96 or not 0 <= extra_right <= 96:
        raise ValueError('Extra margin must be 0..96 reference pixels')
    mask = np.zeros((height, width), np.uint8)
    points = np.floor(POINTS * [width / 1920, height / 1200] + 0.5).astype(np.int32)
    cv2.fillPoly(mask, [points], 255)
    px = int(np.ceil(padding * width / 1920))
    py = int(np.ceil(padding * height / 1200))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * px + 1, 2 * py + 1)))
    ex = int(np.ceil(extra_right * width / 1920))
    ey = int(np.ceil(extra_top * height / 1200))
    # For dilation, anchor=(ex,0) expands to the right and upward only.
    return cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_RECT, (ex + 1, ey + 1)), anchor=(ex, 0)
    )


def main():
    import cv2

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path)
    p.add_argument('--output', type=Path, default=Path('mask_preview'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(a.image)) if a.image else None
    if a.image and im is None:
        raise ValueError('Image could not be read')
    h, w = im.shape[:2] if im is not None else (1200, 1920)
    excluded = make_mask(w, h)
    valid = 255 - excluded
    cv2.imwrite(str(a.output / 'zed_valid_roi.png'), valid)
    # This silhouette reaches the lower/right image borders: its complement is
    # one polygon, without holes. No automatic learning from arbitrary foreground.
    # Extra SDK contour margin protects rounding when image resolution is reduced.
    radius = int(np.ceil(12 * w / 1920))
    sdk_valid = cv2.erode(
        valid,
        np.ones((2 * radius + 1, 2 * radius + 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    contours, _ = cv2.findContours(sdk_valid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2) / [w, h]
    (a.output / 'valid_polygon.json').write_text(json.dumps(polygon.tolist()) + '\n')
    if im is not None:
        tint = im.copy()
        tint[excluded != 0] = [0, 0, 255]
        overlay = cv2.addWeighted(im, 0.65, tint, 0.35, 0.0)
        cv2.imwrite(str(a.output / 'head_overlay.png'), overlay)
    print(
        'Saved mask. White=valid; black=excluded. Polygon is a ZED VALID region, not the excluded head.'
    )
    print(
        'Margin: 64 px above/right, 32 px left/below at 1920x1200. Motion envelope remains unverified.'
    )
    print('Recheck after remounting; masking does not reveal hidden space.')


if __name__ == '__main__':
    main()
