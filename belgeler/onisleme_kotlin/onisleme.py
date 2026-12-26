"""Kotlin fillModelInput ile egitimdeki letterbox (cv2 bilinear) kiyasi. arg: kume klasoru, bolmeler, sinif, donus. Calistirma: README.md"""
import os,sys,subprocess,tempfile,numpy as np,cv2,torch,shutil
from pathlib import Path
from PIL import Image,ImageOps
from torchvision.ops import nms,box_iou
from map import tp_ultra,ap
if len(sys.argv)!=5: sys.exit("kullanim: python onisleme.py KUME_KLASORU BOLMELER SINIF DONUS   (ornek: ... test 1 90)")
P=Path(__file__).resolve().parents[2]; root=Path(sys.argv[1]); splits=sys.argv[2].split(","); cls=int(sys.argv[3]); rot=int(sys.argv[4])
classes=[P/"uygulama/app/build/tmp/kotlin-classes"/d for d in ("release","releaseUnitTest")]   # gradlew testReleaseUnitTest uretir
stdlib=sorted(Path(os.environ.get("GRADLE_USER_HOME",Path.home()/".gradle")).glob("caches/modules-2/files-2.1/org.jetbrains.kotlin/kotlin-stdlib/2.1.0/*/kotlin-stdlib-2.1.0.jar"))
if not (classes[1]/"MainKt.class").exists() or not stdlib: sys.exit("Once uygulama klasorunde: gradlew testReleaseUnitTest")
net=cv2.dnn.readNetFromONNX(np.fromfile(P/"belgeler/v6-sonuclari/weights/birlesik.onnx",np.uint8))   # bayt olarak: yolda Turkce harf olabilir
tmp=Path(tempfile.mkdtemp()); L=[]; items=[]
for sp in splits:
    for f in sorted((root/"images"/sp).iterdir()):
        im=ImageOps.exif_transpose(Image.open(f)).convert("RGB"); im=im.crop((0,0,im.width//2*2,im.height//2*2)); a=np.array(im)
        s=np.ascontiguousarray(np.rot90(a,1) if rot==90 else a).astype(np.float64)   # sensor: 90 derece donuk kare
        R,G,B=s[...,0],s[...,1],s[...,2]; Y=.299*R+.587*G+.114*B; U=(B-Y)/1.772+128; V=(R-Y)/1.402+128
        d=lambda p:p.reshape(p.shape[0]//2,2,p.shape[1]//2,2).mean((1,3)); q=lambda p:np.clip(np.rint(p),0,255).astype(np.uint8).tobytes()
        n=f"{len(items)}"; (tmp/(n+".yuv")).write_bytes(q(Y)+q(d(U))+q(d(V))); L.append(f"{n} {s.shape[1]} {s.shape[0]} {rot}"); items.append((f,sp,a))
(tmp/"liste.txt").write_text("\n".join(L))
subprocess.run(["java","-cp",os.pathsep.join(map(str,[*classes,stdlib[0]])),"MainKt",str(tmp)],check=True)
def ref(a,mode):
    h,w=a.shape[:2]; s=416/max(h,w); W,H=round(w*s),round(h*s); x,y=round((416-W)/2-.1),round((416-H)/2-.1)
    c=np.full((416,416,3),114,np.uint8); c[y:y+H,x:x+W]=cv2.resize(a,(W,H),interpolation=mode); return c.astype(np.float32)/255,(x,y,W,H)
def pred(x):
    net.setInput(x.transpose(2,0,1)[None].copy()); o=net.forward()[0].T; s=o[:,4+cls]; k=s>=.001; b=o[k,:4]; s=s[k]; b=np.c_[b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2].astype(np.float32).reshape(-1,4)
    i=nms(torch.from_numpy(b),torch.from_numpy(s),.7)[:300].numpy(); return b[i],s[i]
dif=[];st={"egitim":[],"uygulama":[]};found={};N=0;rows=[]
for i,(f,sp,a) in enumerate(items):
    k=np.fromfile(tmp/f"{i}.f32","<f4").reshape(416,416,3); r,(x,y,W,H)=ref(a,cv2.INTER_LINEAR); nn,_=ref(a,cv2.INTER_NEAREST)
    e=abs(k-r)*255; dif.append((e.mean(),np.median(e),(e<=2).mean(),np.percentile(e,99),e.max()))
    g=np.array([[float(v) for v in l.split()[1:5]] for l in (root/"labels"/sp/(f.stem+".txt")).read_text().splitlines() if l.strip()],np.float32).reshape(-1,4); g=g*[W,H,W,H]+[x,y,0,0]; g=np.c_[g[:,:2]-g[:,2:]/2,g[:,:2]+g[:,2:]/2].astype(np.float32); N+=len(g); row=[]
    for t,inp in (("egitim",r),("uygulama",k)):
        b,s=pred(inp); st[t].append((tp_ultra(torch.from_numpy(b),torch.from_numpy(g)) if len(g) and len(b) else np.zeros((len(b),10),bool),s))
        m=s.argmax() if len(s) else None; c=float(s[m]) if len(s) else 0.; ok=c>=.4 and (len(g)==0 or float(box_iou(torch.from_numpy(b[m:m+1]),torch.from_numpy(g)).max())>=.5)
        found.setdefault((t,len(g)>0),[]).append(ok); row+=[c>=.4,c]
    rows.append(row)
d=np.array(dif); print(root.name,len(items),"goruntu | ort. fark %.2f/255, medyan %.2f, farki<=2 olan piksel %%%.1f, %%99 %.0f, en buyuk %.0f"%(d[:,0].mean(),np.median(d[:,1]),d[:,2].mean()*100,d[:,3].mean(),d[:,4].max()))
R=np.array(rows,float); print("var/yok karari degisen:",int((R[:,0]!=R[:,2]).sum()),"/",len(R),"| guven farki ort %.3f en buyuk %.3f"%(abs(R[:,1]-R[:,3]).mean(),abs(R[:,1]-R[:,3]).max()))
for k,v in found.items(): print(" ",k[0],"bulunan" if k[1] else "yanlis alarm",sum(v),"/",len(v))
for t,v in st.items():
    p=ap(np.concatenate([q[0] for q in v]),np.concatenate([q[1] for q in v]),N); print("  %s mAP50 %.3f mAP50-95 %.3f"%(t,p[0],p.mean()))
shutil.rmtree(tmp)
