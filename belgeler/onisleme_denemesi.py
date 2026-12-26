"""Ön işleme denemesi: aynı TFLite model, kendi 91 test fotoğrafı, ham ve işlenmiş (CLAHE, histogram eşitleme,
keskinleştirme). Model ham görüntüyle eğitildi; bu yüzden sonuç 'işlemin faydası' değil 'bu modelde faydası' ölçer."""
import json, os
import numpy as np
import cv2
from PIL import Image, ImageOps
from ai_edge_litert.interpreter import Interpreter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TFL = ROOT + r"\uygulama\app\src\main\assets\karekod_yolo.tflite"
B = ROOT + r"\egitim\v6\benim"
it = Interpreter(model_path=TFL); it.allocate_tensors()
ii, oo = it.get_input_details()[0], it.get_output_details()[0]


def ham(rgb): return rgb
def clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
def histeq(rgb):
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb); y[..., 0] = cv2.equalizeHist(y[..., 0])
    return cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB)
def keskin(rgb):
    return cv2.addWeighted(rgb, 1.5, cv2.GaussianBlur(rgb, (0, 0), 3), -0.5, 0)

VARIANTS = {"ham": ham, "clahe": clahe, "hist_esitleme": histeq, "keskinlestirme": keskin}


def letterbox(rgb):
    h, w = rgb.shape[:2]; s = min(416 / w, 416 / h)
    nw, nh = round(w * s), round(h * s)
    px, py = (416 - nw) // 2, (416 - nh) // 2
    c = np.full((416, 416, 3), 114, np.uint8)
    c[py:py + nh, px:px + nw] = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    return c.astype(np.float32)[None] / 255.0, s, px, py


def nms(b, s, thr=0.7):
    idx = np.argsort(-s); keep = []
    while len(idx):
        i = idx[0]; keep.append(i)
        if len(idx) == 1: break
        r = idx[1:]
        x1 = np.maximum(b[i, 0], b[r, 0]); y1 = np.maximum(b[i, 1], b[r, 1])
        x2 = np.minimum(b[i, 2], b[r, 2]); y2 = np.minimum(b[i, 3], b[r, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        a = lambda q: (q[..., 2] - q[..., 0]) * (q[..., 3] - q[..., 1])
        idx = r[inter / (a(b[i]) + a(b[r]) - inter + 1e-9) < thr]
    return keep


def detect_box(x, conf=0.4):
    it.set_tensor(ii["index"], x.astype(ii["dtype"])); it.invoke()
    o = np.asarray(it.get_tensor(oo["index"]))[0]
    if o.shape[0] != 6: o = o.T
    xywh, sc = o[:4].T, o[4:].T
    cls, s = sc.argmax(1), sc.max(1); m = (s >= conf) & (cls == 0)
    xywh, s = xywh[m], s[m]
    if xywh.size and xywh.max() <= 1.5: xywh = xywh * 416
    b = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                  xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
    return [(float(s[i]), b[i]) for i in (nms(b, s) if len(s) else [])]


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


rows = []
for split in ("test", "test2"):
    d = B + f"\\images\\{split}"
    for f in sorted(os.listdir(d)):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(os.path.join(d, f))).convert("RGB"))
        H, W = rgb.shape[:2]
        lab = [l.split() for l in open(B + f"\\labels\\{split}\\" + os.path.splitext(f)[0] + ".txt").read().split("\n") if l.strip()]
        gt = [(float(c) - float(w) / 2, float(y) - float(h) / 2, float(c) + float(w) / 2, float(y) + float(h) / 2)
              for k, c, y, w, h in lab if k == "0"]
        row = dict(split=split, file=f, has_box=bool(gt))
        for name, fn in VARIANTS.items():
            x, s, px, py = letterbox(fn(rgb))
            dets = detect_box(x)
            row[name] = bool(dets)
            best = max(dets, key=lambda t: t[0])[1] if dets else None
            row[name + "_dogru"] = bool(gt and best is not None and any(
                iou(((best[0] - px) / s / W, (best[1] - py) / s / H, (best[2] - px) / s / W, (best[3] - py) / s / H), g) >= 0.5 for g in gt))
        rows.append(row)
json.dump(rows, open("onisleme.json", "w"), indent=1)

print("görüntü", len(rows))
for name in VARIANTS:
    t = [r for r in rows if r["split"] == "test"]
    pos = [r for r in t if r["has_box"]]; neg = [r for r in t if not r["has_box"]]
    t2 = [r for r in rows if r["split"] == "test2"]
    print(f"{name:15s} test bulunan {sum(r[name] for r in pos)}/{len(pos)} (doğru yerde {sum(r[name+'_dogru'] for r in pos)}) "
          f"yanlış alarm {sum(r[name] for r in neg)}/{len(neg)} | test2 bulunan {sum(r[name] for r in t2)}/{len(t2)} "
          f"(doğru yerde {sum(r[name+'_dogru'] for r in t2)})")
for name in list(VARIANTS)[1:]:
    ch = [r for r in rows if r[name] != r["ham"]]
    print(name, "kararı ham'dan farklı olan görüntü:", len(ch), "| kazanılan(bulunan)", sum(1 for r in ch if r["has_box"] and r[name]),
          "kaybedilen(bulunan)", sum(1 for r in ch if r["has_box"] and not r[name]),
          "yeni yanlış alarm", sum(1 for r in ch if not r["has_box"] and r[name]), "kalkan yanlış alarm", sum(1 for r in ch if not r["has_box"] and not r[name]))
