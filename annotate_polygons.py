#!/usr/bin/env python3
import geopandas as gpd
from pathlib import Path

# Dust RGB guideline mapping
CATEGORY_MAP = {
    "Dust": {"id": 1, "color": "#FF00FF"},      # magenta
    "Cirrus": {"id": 2, "color": "#0000AA"},    # blue/black
    "ThickCloud": {"id": 3, "color": "#FF0000"},# red
    "ThinCloud": {"id": 4, "color": "#00FF00"}, # greenish
    "Surface": {"id": 5, "color": "#AAAA00"}    # yellow/brown desert
}

def annotate_geojson(in_geojson: Path, out_geojson: Path, category="Dust"):
    gdf = gpd.read_file(in_geojson)

    # Add annotation fields
    gdf["poly_id"] = range(1, len(gdf) + 1)
    gdf["category"] = category
    gdf["class_id"] = CATEGORY_MAP[category]["id"]
    gdf["color"] = CATEGORY_MAP[category]["color"]

    # Save new file
    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_geojson, driver="GeoJSON")
    print(f"Annotated polygons saved to {out_geojson}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-geojson", type=Path, required=True)
    ap.add_argument("--out-geojson", type=Path, required=True)
    ap.add_argument("--category", type=str, choices=CATEGORY_MAP.keys(), default="Dust")
    args = ap.parse_args()

    annotate_geojson(args.in_geojson, args.out_geojson, args.category)
