import json, os
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = ROOT + r"\belgeler\v6-sonuclari\weights\birlesik.onnx"
TFL = ROOT + r"\uygulama\app\src\main\assets\karekod_yolo.tflite"

B = ROOT + r"\egitim\v6\benim"
import hashlib
print("md5", hashlib.md5(open(TFL,"rb").read()).hexdigest())

def prep(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    r = min(416 / im.width, 416 / im.height)
    nw, nh = round(im.width * r), round(im.height * r)
    rs = im.resize((nw, nh), Image.BILINEAR)
    c = Image.new("RGB", (416, 416), (114, 114, 114))
    c.paste(rs, ((416 - nw) // 2, (416 - nh) // 2))
    return np.asarray(c, dtype=np.float32)[None] / 255.0

so = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
iname = so.get_inputs()[0].name
it = Interpreter(model_path=TFL); it.allocate_tensors()
ii, oo = it.get_input_details()[0], it.get_output_details()[0]
print("onnx in", so.get_inputs()[0].shape, "out", so.get_outputs()[0].shape, "| tflite in", ii['shape'], "out", oo['shape'])

def run_onnx(x):  # x NHWC
    return so.run(None, {iname: x.transpose(0, 3, 1, 2)})[0]
def run_tfl(x):
    it.set_tensor(ii['index'], x.astype(ii['dtype'])); it.invoke()
    return it.get_tensor(oo['index'])

def norm(o):
    o = np.asarray(o)[0]
    if o.shape[0] != 6: o = o.T
    return o  # 6 x 3549

def nms(boxes, scores, thr=0.7):
    idx = np.argsort(-scores); keep = []
    while len(idx):
        i = idx[0]; keep.append(i)
        if len(idx) == 1: break
        r = idx[1:]
        xx1 = np.maximum(boxes[i,0], boxes[r,0]); yy1 = np.maximum(boxes[i,1], boxes[r,1])
        xx2 = np.minimum(boxes[i,2], boxes[r,2]); yy2 = np.minimum(boxes[i,3], boxes[r,3])
        inter = np.clip(xx2-xx1,0,None)*np.clip(yy2-yy1,0,None)
        a = lambda b: (b[...,2]-b[...,0])*(b[...,3]-b[...,1])
        iou = inter/(a(boxes[i])+a(boxes[r])-inter+1e-9)
        idx = r[iou < thr]
    return keep

def detect(o, conf=0.4):
    o = norm(o); xywh = o[:4].T; sc = o[4:].T
    cls = sc.argmax(1); s = sc.max(1); m = s >= conf
    xywh, cls, s = xywh[m], cls[m], s[m]
    if xywh.size and xywh.max() <= 1.5: xywh = xywh * 416  # normalised tflite
    b = np.stack([xywh[:,0]-xywh[:,2]/2, xywh[:,1]-xywh[:,3]/2, xywh[:,0]+xywh[:,2]/2, xywh[:,1]+xywh[:,3]/2], 1)
    out = []
    for c in (0, 1):
        k = np.where(cls == c)[0]
        for i in nms(b[k], s[k]) if len(k) else []:
            out.append((c, float(s[k][i]), b[k][i]))
    return out

def iou(a, b):
    xx1=max(a[0],b[0]);yy1=max(a[1],b[1]);xx2=min(a[2],b[2]);yy2=min(a[3],b[3])
    i=max(0,xx2-xx1)*max(0,yy2-yy1); u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/u if u>0 else 0

rows = []; maxdiff = []; corr = []
for split in ("test", "test2"):
    d = B + f"\\images\\{split}"
    for f in sorted(os.listdir(d)):
        x = prep(os.path.join(d, f))
        a, b = norm(run_onnx(x)), norm(run_tfl(x))
        maxdiff.append(float(np.abs(a - b).max())); corr.append(float(np.corrcoef(a[4:].ravel(), b[4:].ravel())[0,1]))
        lab = open(B + f"\\labels\\{split}\\" + os.path.splitext(f)[0] + ".txt").read().split("\n")
        gt = [l for l in lab if l.strip()]
        has_box = any(l.split()[0] == "0" for l in gt)
        da, db = detect(a[None]), detect(b[None])
        # eşleşme: onnx tespitleri ile tflite tespitleri
        matched = sum(1 for (c1, s1, b1) in da if any(c1 == c2 and iou(b1, b2) >= 0.5 for (c2, s2, b2) in db))
        rows.append(dict(split=split, file=f, has_box=has_box, onnx_box=any(c==0 for c,_,_ in da), tfl_box=any(c==0 for c,_,_ in db),
                         onnx_n=len(da), tfl_n=len(db), matched=matched,
                         ious=[float(max(iou(b1,b2) for (c2,s2,b2) in db if c2==c1)) for (c1,s1,b1) in da if any(c2==c1 for (c2,_,_) in db)], max_score_diff=max([abs(s1-s2) for (c1,s1,b1) in da for (c2,s2,b2) in db if c1==c2 and iou(b1,b2)>=0.5] or [0])))
json.dump(rows, open(ROOT + r"\belgeler\esdeger_sonuc.json", "w"), indent=1)
print("görüntü:", len(rows))
print("ham çıktı: en büyük mutlak fark ortalama/en yüksek", np.mean(maxdiff), np.max(maxdiff), "| sınıf puanı korelasyonu min", np.min(corr))
tot_a = sum(r['onnx_n'] for r in rows); tot_b = sum(r['tfl_n'] for r in rows); mt = sum(r['matched'] for r in rows)
print("tespit sayısı onnx", tot_a, "tflite", tot_b, "eşleşen (aynı sınıf, IoU>=0.5)", mt)
print("görüntü düzeyinde kutu kararı farklı:", sum(1 for r in rows if r['onnx_box'] != r['tfl_box']))
print("en büyük puan farkı (eşleşenlerde):", max(r['max_score_diff'] for r in rows))
for split in ("test", "test2"):
    R = [r for r in rows if r['split'] == split]
    pos = [r for r in R if r['has_box']]; neg = [r for r in R if not r['has_box']]
    for name in ("onnx_box", "tfl_box"):
        print(split, name, "bulunan", sum(r[name] for r in pos), "/", len(pos), "yanlış alarm", sum(r[name] for r in neg), "/", len(neg))

ious=[v for r in rows for v in r['ious']]
print("eşleşen kutularda IoU ortalama", np.mean(ious), "en düşük", np.min(ious), "n", len(ious))
rng=np.random.default_rng(42)
def boot(vals):
    v=np.array(vals,float); m=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(1000)]
    return v.mean(), np.percentile(m,2.5), np.percentile(m,97.5)
pos=[r for r in rows if r['split']=='test' and r['has_box']]; neg=[r for r in rows if r['split']=='test' and not r['has_box']]
p2=[r for r in rows if r['split']=='test2']
print("TFLite test bulma", boot([r['tfl_box'] for r in pos]))
print("TFLite test yanlış alarm", boot([r['tfl_box'] for r in neg]))
print("TFLite test2 bulma", boot([r['tfl_box'] for r in p2]))
print("ONNX test bulma", boot([r['onnx_box'] for r in pos]), "FA", boot([r['onnx_box'] for r in neg]))
