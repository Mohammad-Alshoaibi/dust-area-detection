import argparse, torch, numpy as np, rasterio, cv2, geopandas as gpd
from pathlib import Path
from shapely.geometry import shape
from rasterio.features import shapes
import segmentation_models_pytorch as smp

def polygonize(mask, transform, crs, out_path):
    geoms=[shape(geom) for geom,val in shapes(mask,mask=mask==1,transform=transform) if val==1]
    gpd.GeoDataFrame(geometry=geoms, crs=crs).to_file(out_path, driver="GeoJSON")
    print("wrote", out_path)

def run(tif, weights, out_geojson, tile=512, thr=0.5):
    with rasterio.open(tif) as src:
        img=src.read([1,2,3]).astype("float32")/255.0
        T,CRS=src.transform,src.crs
    H,W=img.shape[1:]
    model=smp.Unet("resnet18",in_channels=3,classes=1)
    model.load_state_dict(torch.load(weights,map_location="cpu")); model.eval()
    mask=np.zeros((H,W),dtype="uint8")
    for y in range(0,H,tile):
        for x in range(0,W,tile):
            patch=img[:,y:y+tile,x:x+tile]
            if patch.shape[1]<tile or patch.shape[2]<tile: continue
            inp=torch.from_numpy(patch).unsqueeze(0)
            with torch.no_grad():
                out=torch.sigmoid(model(inp))
            m=(out[0,0].numpy()>thr).astype("uint8")
            mask[y:y+tile,x:x+tile]=m
    polygonize(mask,T,CRS,out_geojson)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--tif",required=True)
    ap.add_argument("--weights",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--tile",type=int,default=512)
    ap.add_argument("--thr",type=float,default=0.5)
    args=ap.parse_args()
    run(args.tif,args.weights,args.out,args.tile,args.thr)
