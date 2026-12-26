"""False alarms of a model on the held-out negatives: table (CSV) + picture. Usage: python yanlis_alarm.py ilac-sonuc7"""
import csv, json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw
here = Path(__file__).resolve().parent
run = here / sys.argv[1]
net = cv2.dnn.readNetFromONNX(str(run / 'weights/birlesik.onnx'))
names = json.load(open(here / 'fotograflar/kagit/sira.json'))
product = {names.index(r['dosya']): r['urun'] for r in csv.DictReader(open(here / 'fotograflar/bolme.csv'))}
rows, tiles = [], []
for path in sorted((here / 'script-v6/benim/images/test').glob('*.jpg')):
    if (here / 'script-v6/benim/labels/test' / (path.stem + '.txt')).read_text().strip():
        continue
    img = cv2.imread(str(path)); h, w = img.shape[:2]; s = 416 / max(h, w); nw, nh = round(w * s), round(h * s)
    c = np.full((416, 416, 3), 114, np.uint8); y, x = (416 - nh) // 2, (416 - nw) // 2
    c[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh))
    net.setInput(cv2.dnn.blobFromImage(c, 1 / 255, (416, 416), swapRB=True)); o = net.forward()[0]
    j = int(o[4].argmax()); conf = float(o[4, j])
    if conf < .5:
        continue
    cx, cy, bw, bh = o[:4, j]
    box = [round(float(v) / s) for v in (cx - bw / 2 - x, cy - bh / 2 - y, cx + bw / 2 - x, cy + bh / 2 - y)]
    i = int(path.stem.split('_')[1])
    rows.append([path.name, product[i], round(conf, 2), *box])
    im = Image.open(path).convert('RGB'); ImageDraw.Draw(im).rectangle(box, outline=(255, 0, 0), width=8)
    im.thumbnail((400, 400)); tiles.append((im, f'{i} {product[i]} {conf:.2f}'))
with open(run / 'yanlis_alarm.csv', 'w', newline='', encoding='utf-8') as f:
    csv.writer(f).writerows([['dosya', 'urun', 'guven', 'x1', 'y1', 'x2', 'y2'], *rows])
sheet = Image.new('RGB', (2000, 400 * ((len(tiles) + 4) // 5)), 'white')
for k, (im, text) in enumerate(tiles):
    px, py = k % 5 * 400, k // 5 * 400; sheet.paste(im, (px, py))
    d = ImageDraw.Draw(sheet); d.rectangle((px, py, px + 190, py + 18), fill='black'); d.text((px + 4, py + 3), text, fill='yellow')
sheet.save(run / 'yanlis_alarm.jpg', quality=88)
for r in rows: print(r[:3])
