import sys,numpy as np,cv2,torch
from pathlib import Path
from PIL import Image
from torchvision.ops import nms,box_iou
T=np.linspace(.5,.95,10)
def tp_kod(pb,gb):            # kaggle_compare_diger.tp_matrix (tek sinif)
    c=np.zeros((len(pb),10),bool); iou=box_iou(gb,pb).numpy()
    for k,t in enumerate(T):
        g,p=np.nonzero(iou>=t)
        if len(g):
            m=np.c_[g,p,iou[g,p]]; m=m[m[:,2].argsort()[::-1]]
            m=m[np.unique(m[:,1],return_index=True)[1]]; m=m[np.unique(m[:,0],return_index=True)[1]]
            c[m[:,1].astype(int),k]=True
    return c
def tp_ultra(pb,gb):          # Ultralytics match_predictions: ikinci unique oncesi siralama yok, onceki sira IoU
    c=np.zeros((len(pb),10),bool); iou=box_iou(gb,pb).numpy()
    for k,t in enumerate(T):
        m=np.array(np.nonzero(iou>=t)).T
        if len(m):
            if len(m)>1:
                m=m[iou[m[:,0],m[:,1]].argsort()[::-1]]; m=m[np.unique(m[:,1],return_index=True)[1]]; m=m[np.unique(m[:,0],return_index=True)[1]]
            c[m[:,1],k]=True
    return c
def ap(tp,conf,n):
    o=np.argsort(-conf); tp=tp[o]; tc=tp.cumsum(0); r=tc/n; p=tc/np.arange(1,len(tp)+1)[:,None]; x=np.linspace(0,1,101); a=[]
    for k in range(10):
        mr=np.r_[0,r[:,k],1]; mp=np.r_[1,p[:,k],0]; mp=np.flip(np.maximum.accumulate(np.flip(mp))); a.append(np.trapezoid(np.interp(x,mr,mp),x))
    return np.array(a)
if __name__=="__main__":
    root=Path(sys.argv[1]); net=cv2.dnn.readNetFromONNX(sys.argv[2])
    acc={}
    sh=[]
    for f in sorted((root/"images/test").glob("*.jpg")):
        im=Image.open(f).convert("RGB"); a=np.array(im)
        L=np.array([[float(v) for v in l.split()[1:5]] for l in (root/"labels/test"/(f.stem+".txt")).read_text().splitlines()],np.float32)*416
        gb=torch.from_numpy(np.c_[L[:,:2]-L[:,2:]/2,L[:,:2]+L[:,2:]/2])
        for tag,x in (("cv2",cv2.resize(a,(416,416),interpolation=cv2.INTER_LINEAR)),("PIL",np.array(im.resize((416,416),Image.BILINEAR)))):
            net.setInput((x.transpose(2,0,1)[None]/255.).astype(np.float32)); o=net.forward()[0].T
            s=o[:,4]; k=s>=.001; b=o[k,:4]; s=s[k]; b=np.c_[b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2].astype(np.float32)
            i=nms(torch.from_numpy(b),torch.from_numpy(s),.7)[:300].numpy(); pb=torch.from_numpy(b[i])
            for nm,fn in (("kod",tp_kod),("ultra",tp_ultra)): acc.setdefault((tag,nm),[]).append((fn(pb,gb),s[i]))
    N=228
    for k,v in acc.items():
        r=ap(np.concatenate([q[0] for q in v]),np.concatenate([q[1] for q in v]),N); print(k,"mAP50 %.3f mAP50-95 %.3f"%(r[0],r.mean()),r.round(2))
