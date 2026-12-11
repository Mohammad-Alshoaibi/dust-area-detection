from pathlib import Path
import geopandas as gpd, rasterio
from rasterio.features import rasterize

def rasterize_one(tif_path: Path, geojson_path: Path, out_mask: Path):
    with rasterio.open(tif_path) as src:
        H,W=src.height,src.width; T,CRS=src.transform,src.crs
        prof=src.profile.copy(); prof.update(count=1,dtype="uint8")
    if not geojson_path.exists(): return
    gdf=gpd.read_file(geojson_path).to_crs(CRS)
    shapes=[(g,1) for g in gdf.geometry if g is not None and not g.is_empty]
    m=rasterize(shapes, out_shape=(H,W), transform=T, fill=0, dtype="uint8")
    out_mask.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_mask,"w",**prof) as dst: dst.write(m,1)
    print("wrote", out_mask)

if __name__=="__main__":
    root=Path(".")
    for day in ["2025-06-15","2025-06-16"]:
        for tif in sorted((root/"data/images"/day).glob("*.tif")):
            gt=root/"outputs/threshold_gt"/day/f"{tif.stem}_gt.geojson"
            out=root/"data/labels_gt"/f"{tif.stem}_mask.tif"
            rasterize_one(tif, gt, out)
