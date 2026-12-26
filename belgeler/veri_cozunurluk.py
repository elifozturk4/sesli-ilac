"""Açık veri setlerinin çözünürlük ve kanal dökümü. Zip açılmadan, yalnız görüntü başlıkları okunur.
Kullanım: python -I veri_cozunurluk.py BarBeR.zip MedicineBoxes.zip cikti.json"""
import io, json, sys, zipfile
from collections import Counter
from PIL import Image

sonuc = {}
for yol in sys.argv[1:3]:
    z = zipfile.ZipFile(yol)
    adlar = [a for a in z.namelist() if a.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    boyut, kip, bicim = Counter(), Counter(), Counter()
    for a in adlar:
        with z.open(a) as f:
            im = Image.open(io.BytesIO(f.read(262144)))  # başlık için dosyanın başı yeter
        boyut[im.size] += 1; kip[im.mode] += 1; bicim[im.format] += 1
    mp = sorted(w * h / 1e6 for (w, h), n in boyut.items() for _ in range(n))
    genis = sorted(w for (w, h), n in boyut.items() for _ in range(n))
    yuk = sorted(h for (w, h), n in boyut.items() for _ in range(n))
    sonuc[yol.replace("\\", "/").split("/")[-1]] = dict(
        goruntu=len(adlar), kip=dict(kip), bicim=dict(bicim), farkli_boyut=len(boyut),
        en_sik=[[*b, n] for b, n in boyut.most_common(5)], mp_en_az=round(mp[0], 2), mp_ortanca=round(mp[len(mp) // 2], 2),
        mp_en_cok=round(mp[-1], 2), genislik=[genis[0], genis[-1]], yukseklik=[yuk[0], yuk[-1]])
json.dump(sonuc, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
