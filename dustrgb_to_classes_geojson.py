# file: dustrgb_to_classes_geojson.py
# Purpose: classify Dust-RGB (3-band uint8) into 8 classes, vectorize to polygons,
#          and add numbered label points for each polygon.

import json
import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape, mapping, Point, Polygon

from skimage.morphology import binary_opening, binary_closing, remove_small_objects, disk
import cv2


# ---------------------------
# Legend / class metadata
# ---------------------------
CLASSES = {
    1: ("dust_or_ash",        "#ff00ff"),  # magenta
    2: ("cirrus_dark",        "#001833"),  # dark blue-black
    3: ("thick_high_cold",    "#0a0a14"),  # very dark
    4: ("midlevel_clouds",    "#00a650"),  # greenish
    5: ("thin_cirrus_desert", "#3bb273"),  # bright green
    6: ("hot_desert_dry_air", "#e6a200"),  # yellow/orange
    7: ("humid_low_levels",   "#4aa3ff"),  # blue
    8: ("dry_low_levels",     "#ff77aa"),  # pink
}


# ---------------------------
# Helpers
# ---------------------------
def _json_default(o):
    """Safe JSON serializer for numpy types."""
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    raise TypeError(f"{type(o)} not serializable")


def representative_point(poly):
    """Stable interior point for labeling."""
    return poly.representative_point()


# ---------------------------
# Classification (HSV rules)
# ---------------------------
def classify_hsv(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    rgb_uint8: (H,W,3) uint8 in RGB order (0..255)
    returns: class map uint8 with values in {0..8}
    """
    img = rgb_uint8.astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)  # H:0..179, S:0..255, V:0..255
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    R, G, B = img[..., 0], img[..., 1], img[..., 2]

    out = np.zeros(H.shape, np.uint8)

    # Base color masks (first-cut; will tune later if needed)
    # Narrower dust to avoid overcatch:
    magenta = ((H >= 150) | (H <= 5)) & (S > 100) & (V > 120)
    pink    = ((H >= 150) | (H <= 5)) & (S >= 40) & (S <= 110) & (V > 120)
    blue    = (H >= 95) & (H <= 125) & (S > 50) & (V > 60)
    yellow  = (H >= 15) & (H <= 45) & (S > 50) & (V > 120)
    green   = (H >= 40) & (H <= 85) & (S > 40) & (V > 60)
    dark    = V < 50
    darkblu = (V < 70) & (B > R)

    # Priority: high clouds -> cirrus -> greens -> desert -> humid -> dry -> dust
    def setmask(mask, code):
        nonlocal out
        out = np.where(mask, np.uint8(code), out)

    setmask(dark, 3)                             # 3: thick high cold cloud
    setmask(darkblu & (~dark), 2)                # 2: cirrus dark
    setmask(green & (S > 120), 5)                # 5: thin cirrus over deserts (brighter green)
    setmask(green & (S <= 120), 4)               # 4: mid-level clouds (greenish)
    setmask(yellow, 6)                            # 6: hot desert / dry air
    setmask(blue, 7)                              # 7: humid low levels (blue)
    setmask(pink & (out == 0), 8)                 # 8: dry low levels (pink)
    setmask(magenta & (out == 0), 1)              # 1: dust/ash (magenta) — last to avoid overlabeling

    return out


# ---------------------------
# Morphological cleaning
# ---------------------------
def postprocess(classmap: np.ndarray, min_pixels: int = 200) -> np.ndarray:
    """
    Light clean-up per class to remove speckles.
    footprint -> scikit-image >= 0.20 API
    """
    out = np.zeros_like(classmap)
    fp = disk(2)  # small structuring element

    for code in np.unique(classmap):
        if int(code) == 0:
            continue
        m = (classmap == code)
        m = binary_opening(m, footprint=fp)
        m = binary_closing(m, footprint=fp)
        m = remove_small_objects(m, min_size=int(min_pixels))
        out[m] = np.uint8(code)

    return out


# ---------------------------
# Vectorization
# ---------------------------
def vectorize(classmap: np.ndarray, transform) -> list[tuple[int, Polygon]]:
    """
    Convert class raster to polygons using rasterio.features.shapes.
    Returns list of (code:int, polygon:shapely).
    """
    feats = []
    for code in [int(c) for c in np.unique(classmap) if int(c) != 0]:
        mask = (classmap == code).astype(np.uint8)
        for geom, val in shapes(mask, transform=transform, connectivity=8):
            if int(val) != 1:
                continue
            poly = shape(geom)
            if not poly.is_valid or poly.is_empty:
                continue
            feats.append((int(code), poly))
    return feats


# ---------------------------
# GeoJSON assembly
# ---------------------------
def make_geojson(feats: list[tuple[int, Polygon]]) -> dict:
    poly_features = []
    label_features = []

    for code, poly in feats:
        code = int(code)
        name, color = CLASSES[code]

        props = {
            "class_code": int(code),
            "class_name": name,
            "fill": color,
            "stroke": "#000000",
        }

        poly_features.append({
            "type": "Feature",
            "geometry": mapping(poly),
            "properties": props,
        })

        # label point
        p = representative_point(poly)
        label_features.append({
            "type": "Feature",
            "geometry": mapping(Point(p.x, p.y)),
            "properties": {
                "role": "label",
                "class_code": int(code),
                "label_text": str(int(code)),
                "class_name": name,
                "fill": color,
                "stroke": "#000000",
            }
        })

    return {
        "type": "FeatureCollection",
        "features": poly_features + label_features,
        "legend": [
            {"code": int(c), "name": CLASSES[c][0], "color": CLASSES[c][1]}
            for c in sorted(CLASSES)
        ]
    }


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_rgb_tif", help="3-band Dust RGB GeoTIFF/PNG (uint8 0..255).")
    ap.add_argument("--output", required=True, help="Output GeoJSON path.")
    ap.add_argument("--min_pixels", type=int, default=200, help="Min connected pixels per polygon.")
    ap.add_argument("--no_clean", action="store_true", help="Disable morphological cleaning.")
    args = ap.parse_args()

    # Read image
    with rasterio.open(args.input_rgb_tif) as src:
        # read first 3 bands
        count = src.count
        if count < 3:
            raise RuntimeError(f"Expected 3 bands but found {count}.")
        rgb = np.stack([src.read(1), src.read(2), src.read(3)], axis=-1)

        # normalize to uint8 if not already
        if rgb.dtype != np.uint8:
            mn = rgb.min(axis=(0, 1), keepdims=True)
            mx = rgb.max(axis=(0, 1), keepdims=True)
            rgb = (255 * (rgb - mn) / (mx - mn + 1e-6)).clip(0, 255).astype(np.uint8)

        # classify
        classmap = classify_hsv(rgb)

        # debug distribution
        uniq, cnt = np.unique(classmap, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(uniq, cnt)}
        print("Class distribution (raw):", dist)

        # clean up or not
        if not args.no_clean:
            classmap = postprocess(classmap, min_pixels=args.min_pixels)
            uniq, cnt = np.unique(classmap, return_counts=True)
            dist = {int(u): int(c) for u, c in zip(uniq, cnt)}
            print("Class distribution (post):", dist)

        # vectorize
        feats = vectorize(classmap, src.transform)

    # assemble geojson
    gj = make_geojson(feats)

    # write
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(gj, f, ensure_ascii=False, default=_json_default)
    print(f"Wrote {args.output} with {len(gj['features'])} features "
          f"({sum(1 for ft in gj['features'] if ft['geometry']['type'] in ('Polygon','MultiPolygon'))} polygons + "
          f"{sum(1 for ft in gj['features'] if ft['properties'].get('role')=='label')} labels)")


if __name__ == "__main__":
    main()
