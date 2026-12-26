"""Hata analizi: hangi görüntü koşulunda kutu bulma bozuluyor? Uygulamadaki model (ONNX hâli), eğitimde görülmeyen
91 kendi fotoğrafım (29 ilaç, 62 ilaç değil), eşik 0,4. Koşullar fotoğrafa yapay olarak uygulanır (gerçek çekim değil).
Kullanım: python kosul_testi.py (proje kökünden)"""
import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

KOK = Path(__file__).resolve().parent.parent
B = KOK / "egitim/v6/benim"
model = ort.InferenceSession(str(KOK / "belgeler/v6-sonuclari/weights/birlesik.onnx"))
girdi = model.get_inputs()[0].name


def skor(rgb):
    """En güçlü ilaç kutusu puanı."""
    h, w = rgb.shape[:2]; s = min(416 / w, 416 / h); nw, nh = round(w * s), round(h * s)
    c = np.full((416, 416, 3), 114, np.uint8); x, y = (416 - nw) // 2, (416 - nh) // 2
    c[y:y + nh, x:x + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return float(model.run(None, {girdi: c.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0, 4].max())


def isik(k): return lambda g, kt: np.clip(g.astype(np.float32) * k, 0, 255).astype(np.uint8)
def bulanik(s): return lambda g, kt: cv2.GaussianBlur(g, (0, 0), s)
def uzak(k):
    def f(g, kt):
        h, w = g.shape[:2]; c = np.full_like(g, 114); a = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        y, x = (h - a.shape[0]) // 2, (w - a.shape[1]) // 2; c[y:y + a.shape[0], x:x + a.shape[1]] = a; return c
    return f
def don(aci):
    def f(g, kt):
        h, w = g.shape[:2]; M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1)
        c, s = abs(M[0, 0]), abs(M[0, 1]); W, H = int(h * s + w * c), int(h * c + w * s)
        M[0, 2] += (W - w) / 2; M[1, 2] += (H - h) / 2
        return cv2.warpAffine(g, M, (W, H), borderValue=(114,) * 3)
    return f
def ort_(oran):
    def f(g, kt):
        g = g.copy()
        for x1, y1, x2, y2 in kt: g[y1:y2, x1:round(x1 + (x2 - x1) * oran)] = 114  # kutunun sol kısmı kapanır
        return g
    return f


KOSUL = {"özgün": lambda g, kt: g, "ışık %50": isik(.5), "ışık %25": isik(.25), "ışık %10": isik(.1), "aşırı parlak %160": isik(1.6),
         "bulanıklık σ=4": bulanik(4), "bulanıklık σ=8": bulanik(8), "bulanıklık σ=16": bulanik(16),
         "ölçek %50 (uzak)": uzak(.5), "ölçek %25 (çok uzak)": uzak(.25), "dönme 15°": don(15), "dönme 45°": don(45),
         "dönme 90°": don(90), "kutunun %25'i kapalı": ort_(.25), "kutunun %50'si kapalı": ort_(.5)}
veri = []
for bolme in ("test", "test2"):
    for p in sorted((B / "images" / bolme).iterdir()):
        g = cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), 1), cv2.COLOR_BGR2RGB); h, w = g.shape[:2]
        kt = []
        for s in (B / "labels" / bolme / f"{p.stem}.txt").read_text().splitlines():
            if s.strip() and s.split()[0] == "0":
                cx, cy, bw, bh = map(float, s.split()[1:])
                kt.append([max(0, round((cx - bw / 2) * w)), max(0, round((cy - bh / 2) * h)), round((cx + bw / 2) * w), round((cy + bh / 2) * h)])
        gri = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
        veri.append(dict(ad=p.name, g=g, kt=kt, keskin=float(cv2.Laplacian(gri, cv2.CV_64F).var()), parlak=float(gri.mean()),
                         alan=max(((c[2] - c[0]) * (c[3] - c[1]) / (w * h) for c in kt), default=0)))
sonuc = {}
for ad, f in KOSUL.items():
    for v in veri: v[ad] = skor(f(v["g"], v["kt"]))
    il = [v for v in veri if v["kt"]]; yok = [v for v in veri if not v["kt"]]
    sonuc[ad] = dict(bulunan=sum(v[ad] >= .4 for v in il), ilac=len(il), yanlis_alarm=sum(v[ad] >= .4 for v in yok), yok=len(yok))
    print(ad, sonuc[ad], flush=True)
il = [v for v in veri if v["kt"]]; med = lambda k, s: round(float(np.median([v[k] for v in s])), 3)
bul, kac = [v for v in il if v["özgün"] >= .4], [v for v in il if v["özgün"] < .4]
gercek = {k: dict(bulunan=med(k, bul), kacan=med(k, kac)) for k in ("keskin", "parlak", "alan")}
print(gercek, len(bul), len(kac)); print([v["ad"] for v in kac])
json.dump(dict(kosullar=sonuc, ozgun_fotograflar=gercek), open(KOK / "belgeler/kosul_testi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
