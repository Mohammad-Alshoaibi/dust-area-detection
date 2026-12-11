#!/usr/bin/env python3
from pathlib import Path
import argparse, numpy as np, cv2, rasterio
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape

def read_rgb8_and_meta(tif_path: Path):
    with rasterio.open(tif_path) as src:
        rgb = src.read([1,2,3]).astype(np.float32)
        if rgb.max() > 1.0: rgb /= 255.0
        rgb8 = (np.clip(rgb,0,1)*255).astype(np.uint8).transpose(1,2,0)
        return rgb8, src.transform, src.crs

def hsv_masks(rgb8):
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV)
    H = (hsv[:,:,0].astype(np.int16) * 2)
    S = hsv[:,:,1].astype(np.int16)
    V = hsv[:,:,2].astype(np.int16)
    strict   = ((H>=290)&(H<=340)&(S>=60)&(V>=30))
    balanced = ((H>=250)&(H<=340)&(S>=35)&(V>=20))
    faint    = ((H>=245)&(H<=345)&(S>=18)&(V>=15))
    dust = strict | balanced | faint
    clouds_red  = (((H<=20)|(H>=355))&(V>=180))
    cold_clouds = ((H>=180)&(H<=240)&(V<=120))
    return (dust & (~clouds_red) & (~cold_clouds)).astype(np.uint8)

def m = morph_clean(m, open_r=1, close_r=1, min_area=120)

    se_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*open_r+1,)*2)
    se_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*close_r+1,)*2)
    if open_r>0: m = cv2.morphologyEx(m,cv2.MORPH_OPEN,se_o)
    if close_r>0: m = cv2.morphologyEx(m,cv2.MORPH_CLOSE,se_c)
    if min_area>0:
        num,lab,stats,_=cv2.connectedComponentsWithStats(m,8)
        keep=np.zeros_like(m)
        for i in range(1,num):
            if stats[i,cv2.CC_STAT_AREA]>=min_area: keep[lab==i]=1
        m=keep
    return m.astype(np.uint8)

def mask_to_geojson(mask, transform, crs, out_geojson: Path):
    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    geoms=[shape(geom) for geom,val in shapes(mask, mask=mask==1, transform=transform) if val==1]
    gpd.GeoDataFrame(geometry=geoms, crs=crs).to_file(out_geojson, driver="GeoJSON")
    print("wrote", out_geojson)

def process_one(tif_path: Path, out_path: Path):
    rgb8,T,CRS=read_rgb8_and_meta(tif_path)
    m=hsv_masks(rgb8); m=morph_clean(m,2,3,60)
    mask_to_geojson(m,T,CRS,out_path)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--in-tif", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args=ap.parse_args()
    process_one(Path(args.in_tif), Path(args.out))
