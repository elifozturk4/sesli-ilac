"""TFLite (telefondaki model) ile PyTorch (birlesik.pt) karşılaştırması, açık veri setlerinin test kümelerinde.

İki model de AYNI girişi alır (letterbox 416, gri 114, RGB, /255; uygulamadaki işlem) ve AYNI çözme + NMS +
ölçü koduyla değerlendirilir; yani fark yalnızca ağırlıkların sayısal biçiminden gelir (float32 -> dinamik aralık
nicemleme). Ölçüler: kesinlik, duyarlılık, mAP50, mAP50-95, %95 bootstrap aralığı ve eşli fark (TFLite - PyTorch);
ayrıca eşik 0,4'te tespit sayıları ve eşleşme.

Kaggle not defterinde (veri paketi ve bu dosyaları içeren veri seti ekli; GPU gerekmez):

    !pip install -q ultralytics
    import glob; betik = glob.glob('/kaggle/input/**/tflite_pt_kaggle.py', recursive=True)[0]
    !python {betik}

Aynı klasörde birlesik.pt, birlesik.tflite, guven_araligi.py, onisleme_kaggle.py, kaggle_compare_diger.py,
kaggle_compare.py ve kaggle_train.py bulunmalıdır. Çıktı: /kaggle/working/tflite_pt.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kaggle_compare_diger import tp_matrix

import guven_araligi as g
from onisleme_kaggle import paired

SIZE, GRAY, CONF_MIN, CONF_APP, NMS_IOU = 416, 114, 0.001, 0.4, 0.7


def letterbox(path: Path):
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = min(SIZE / im.width, SIZE / im.height)
    nw, nh = round(im.width * s), round(im.height * s)
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = Image.new("RGB", (SIZE, SIZE), (GRAY,) * 3)
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    return np.asarray(canvas, np.float32)[None] / 255.0, (im.width, im.height, s, px, py)


def decode(raw: np.ndarray, conf: float):
    """raw: [6, N] (x, y, w, h, kutu puanı, karekod puanı) -> kutular (xyxy, letterbox pikseli), puan, sınıf."""
    import torch
    from torchvision.ops import batched_nms

    xywh, scores = raw[:4].T, raw[4:].T
    cls, best = scores.argmax(1), scores.max(1)
    keep = best >= conf
    xywh, cls, best = xywh[keep], cls[keep], best[keep]
    if xywh.size and xywh.max() <= 1.5:  # TFLite çıktısı 0-1 aralığında
        xywh = xywh * SIZE
    boxes = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2].astype(np.float32)
    idx = batched_nms(torch.from_numpy(boxes), torch.from_numpy(best.astype(np.float32)), torch.from_numpy(cls), NMS_IOU)[:300]
    idx = idx.numpy()
    return boxes[idx], best[idx], cls[idx]


def ground_truth(label: Path, meta) -> np.ndarray:
    w, h, s, px, py = meta
    rows = [r.split() for r in label.read_text(encoding="utf-8").splitlines() if r.strip()]
    xywhn = np.array([[float(v) for v in r[1:5]] for r in rows], np.float32).reshape(-1, 4)
    cx, cy, bw, bh = xywhn[:, 0] * w * s + px, xywhn[:, 1] * h * s + py, xywhn[:, 2] * w * s, xywhn[:, 3] * h * s
    return np.c_[cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2].astype(np.float32)


def main(out: Path | None = None, repeats: int = g.BOOTSTRAP) -> None:
    import torch
    from ultralytics import YOLO, __version__

    data, weight = g.find_data(HERE), g.find_weight(HERE)
    tflite = next(iter(sorted(HERE.rglob("birlesik.tflite"))), None) or next(Path("/kaggle/input").rglob("birlesik.tflite"))
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(model_path=str(tflite))
    it.allocate_tensors()
    ii, oo = it.get_input_details()[0], it.get_output_details()[0]
    net = YOLO(str(weight)).model.float().eval()

    def run_pt(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = net(torch.from_numpy(x).permute(0, 3, 1, 2))
        return np.asarray((y[0] if isinstance(y, (tuple, list)) else y)[0])

    def run_tflite(x: np.ndarray) -> np.ndarray:
        it.set_tensor(ii["index"], x.astype(ii["dtype"]))
        it.invoke()
        o = np.asarray(it.get_tensor(oo["index"]))[0]
        return o if o.shape[0] == 6 else o.T

    result: dict = {"ultralytics": __version__, "tflite": str(tflite.name), "agirlik": str(weight.name),
                    "tekrar": repeats, "tohum": g.SEED}
    for name, wanted in g.SETS.items():
        stats = {"pt": {k: [] for k in ("tp", "conf", "pred_cls", "target_cls")}, "tflite": {k: [] for k in ("tp", "conf", "pred_cls", "target_cls")}}
        counts = {"pt": 0, "tflite": 0, "eslesen": 0}
        for image in sorted((data / name / "images" / "test").glob("*.jpg")):
            x, meta = letterbox(image)
            gt = ground_truth(data / name / "labels" / "test" / f"{image.stem}.txt", meta)
            gc = np.zeros(len(gt), np.int64)
            kept = {}
            for tag, raw in (("pt", run_pt(x)), ("tflite", run_tflite(x))):
                boxes, score, cls = decode(raw, CONF_MIN)
                sel = cls == wanted
                boxes, score = boxes[sel], score[sel]
                pc = np.zeros(len(boxes), np.int64)
                s = stats[tag]
                s["tp"].append(tp_matrix(torch.from_numpy(boxes), pc, torch.from_numpy(gt), gc))
                s["conf"].append(score)
                s["pred_cls"].append(pc)
                s["target_cls"].append(gc)
                kept[tag] = boxes[score >= CONF_APP]
                counts[tag] += len(kept[tag])
            from torchvision.ops import box_iou

            if len(kept["pt"]) and len(kept["tflite"]):
                counts["eslesen"] += int((box_iou(torch.from_numpy(kept["pt"]), torch.from_numpy(kept["tflite"])).max(1).values >= 0.5).sum())
        row = {"goruntu": len(stats["pt"]["conf"]), "tespit_esik_0_4": counts}
        for tag in ("pt", "tflite"):
            point = g.score(stats[tag], np.arange(len(stats[tag]["conf"])))
            row[tag] = {"nokta": dict(zip(g.KEYS, point)), "aralik_95": g.bootstrap(stats[tag], repeats, g.SEED)}
        row["tflite_eksi_pt_fark_95"] = paired(stats["pt"], stats["tflite"], repeats, g.SEED)
        result[name] = row
        print(name, json.dumps({t: row[t]["nokta"] for t in ("pt", "tflite")}), counts, flush=True)
    out = out or (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("."))
    (out / "tflite_pt.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Yazıldı:", out / "tflite_pt.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
