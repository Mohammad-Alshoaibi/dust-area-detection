from pathlib import Path
import rasterio, numpy as np
from rasterio.windows import Window

def save(arr, path): path.parent.mkdir(parents=True, exist_ok=True); np.save(path, arr)

def tiles_for(tif, mask, outx, outy, size=256, stride=256, min_pos_frac=0.02):
    with rasterio.open(tif) as s, rasterio.open(mask) as m:
        H,W=s.height,s.width
        for y in range(0,H-size+1,stride):
            for x in range(0,W-size+1,stride):
                w=Window(x,y,size,size)
                img=s.read([1,2,3],window=w).astype("float32")/255.0
                msk=m.read(1,window=w).astype("float32")
                pos=msk.mean()
                if pos>=min_pos_frac or np.random.rand()<0.2:
                    save(img,outx/f"{tif.stem}_{y}_{x}.npy")
                    save(msk,outy/f"{tif.stem}_{y}_{x}.npy")

if __name__=="__main__":
    root=Path("."); outx=root/"data/tiles_gt/x"; outy=root/"data/tiles_gt/y"
    for day in ["2025-06-15","2025-06-16"]:
        for tif in sorted((root/"data/images"/day).glob("*.tif")):
            mask=root/"data/labels_gt"/f"{tif.stem}_mask.tif"
            if mask.exists(): tiles_for(tif, mask, outx, outy)
            else: print("no GT mask for", tif)
    print("tiles (GT) ready")
