import argparse, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from pathlib import Path

class NPZDataset(Dataset):
    def __init__(self, xdir, ydir):
        self.xfiles = sorted(Path(xdir).glob("*.npy"))
        self.yfiles = sorted(Path(ydir).glob("*.npy"))
    def __len__(self): return len(self.xfiles)
    def __getitem__(self, i):
        x = np.load(self.xfiles[i])            # shape (3, H, W)
        y = np.load(self.yfiles[i])            # shape (H, W)
        x = torch.from_numpy(x).float()        # (3, H, W)  ✅ no permute
        y = torch.from_numpy(y).unsqueeze(0).float()  # (1, H, W)
        return x, y


def train(xdir, ydir, epochs, bs, out):
    ds=NPZDataset(xdir,ydir); n=len(ds); ntr=int(0.8*n)
    tr,val=torch.utils.data.random_split(ds,[ntr,n-ntr])
    tr_dl=DataLoader(tr,batch_size=bs,shuffle=True)
    val_dl=DataLoader(val,batch_size=bs)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=smp.Unet("resnet18",in_channels=3,classes=1).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    loss=nn.BCEWithLogitsLoss()
    for ep in range(1,epochs+1):
        model.train(); tl=0
        for xb,yb in tr_dl:
            xb,yb=xb.to(device),yb.to(device)
            opt.zero_grad(); out=model(xb); l=loss(out,yb); l.backward(); opt.step()
            tl+=l.item()*len(xb)
        vl=0; model.eval()
        with torch.no_grad():
            for xb,yb in val_dl:
                xb,yb=xb.to(device),yb.to(device)
                out=model(xb); vl+=loss(out,yb).item()*len(xb)
        print(f"epoch {ep} | train {tl/ntr:.4f} | val {vl/(n-ntr):.4f}")
    torch.save(model.state_dict(), out); print("saved", out)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--xdir",default="data/tiles_gt/x")
    ap.add_argument("--ydir",default="data/tiles_gt/y")
    ap.add_argument("--epochs",type=int,default=15)
    ap.add_argument("--bs",type=int,default=4)
    ap.add_argument("--out",default="outputs/models/unet_gt.pt")
    args=ap.parse_args()
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    train(args.xdir,args.ydir,args.epochs,args.bs,args.out)
