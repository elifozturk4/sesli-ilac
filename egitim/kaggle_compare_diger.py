"""Başka model aileleriyle karşılaştırma: aynı veri, aynı test kümeleri, aynı ölçüler (Ultralytics ap_per_class).

Eklenen modeller (kaggle_compare.py'deki beş YOLO modelinin yanına):
  - SSDLite320-MobileNetV3-Large (torchvision, ImageNet ön eğitimli omurga): mobil için tasarlanmış CNN dedektör.
  - RT-DETR-L (Ultralytics, COCO ön eğitimli): transformer tabanlı dedektör.

Kaggle not defterinde (GPU ve İnternet açık; veri seti ile bu betiği ve kaggle_compare.py, kaggle_train.py,
karekod.pt dosyalarını içeren betik veri seti eklenmiş):

    !pip install -q ultralytics
    import glob; betik = glob.glob('/kaggle/input/**/kaggle_compare_diger.py', recursive=True)[0]
    !python {betik}

Önce SSDLite çalışır (kısa sürer, hata varsa erken görünür), sonra RT-DETR. Biri hata verirse diğeri sürer.
Çıktı: /kaggle/working/diger/ozet.json. ODQ_DEBUG=1 ile küçük deneme turu çalışır.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

import kaggle_compare as kc
from kaggle_train import CLASS_OF, DEBUG, SETTINGS

SIZE = 320  # SSDLite320 girişi; görüntüler kareye ezilir (YOLO'da letterbox var, burada yok)
SSD_NAME = "ssdlite320_mobilenetv3"


def tp_matrix(pb, pc, gb, gc) -> np.ndarray:
    """Her tahmin için 10 IoU eşiğinde (0,50-0,95) doğru mu; Ultralytics match_predictions ile aynı eşleme."""
    from torchvision.ops import box_iou

    correct = np.zeros((len(pb), 10), bool)
    if len(pb) and len(gb):
        iou = box_iou(gb, pb).numpy() * (gc[:, None] == pc[None])
        for k, thr in enumerate(np.linspace(0.5, 0.95, 10)):
            g, p = np.nonzero(iou >= thr)
            if len(g):
                m = np.c_[g, p, iou[g, p]]
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
                correct[m[:, 1].astype(int), k] = True
    return correct


def metrics(stats: dict[str, list]) -> dict[str, float]:
    from ultralytics.utils.metrics import ap_per_class

    cat = {k: np.concatenate(v, 0) for k, v in stats.items()}
    _, _, p, r, _, ap, *_ = ap_per_class(cat["tp"], cat["conf"], cat["pred_cls"], cat["target_cls"])
    return {"precision": float(p.mean()), "recall": float(r.mean()), "mAP50": float(ap[:, 0].mean()),
            "mAP50_95": float(ap.mean())}


def collate(batch):
    return tuple(zip(*batch, strict=True))


def loader(merged: Path, folder: str, train: bool, batch: int):
    import torch
    from PIL import Image
    from torchvision.transforms import ColorJitter
    from torchvision.transforms.functional import to_tensor

    jitter = ColorJitter(0.4, 0.4, 0.6)

    class Boxes(torch.utils.data.Dataset):
        files = sorted((merged / "images" / folder).glob("*.jpg"))

        def __len__(self):
            return len(self.files)

        def __getitem__(self, i):
            path = self.files[i]
            x = to_tensor(Image.open(path).convert("RGB").resize((SIZE, SIZE)))
            rows = [r.split() for r in (merged / "labels" / folder / f"{path.stem}.txt").read_text().splitlines() if r.strip()]
            cls = np.array([int(r[0]) for r in rows], np.int64)
            xywh = np.array([[float(v) for v in r[1:5]] for r in rows], np.float32).reshape(-1, 4) * SIZE
            boxes = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2].astype(np.float32)
            return (jitter(x) if train else x), {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(cls + 1)}

    return torch.utils.data.DataLoader(Boxes(), batch_size=batch, shuffle=train, num_workers=0 if os.name == "nt" else 2,
                                       collate_fn=collate, drop_last=train)


def evaluate(model, data, device: str) -> tuple[dict[str, float], float]:
    import torch

    model.eval()
    stats: dict[str, list] = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
    elapsed, count = 0.0, 0
    with torch.no_grad():
        for xs, ts in data:
            t0 = time.time()
            out = model([x.to(device) for x in xs])
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed, count = elapsed + time.time() - t0, count + len(xs)
            for o, t in zip(out, ts, strict=True):
                pb, pc = o["boxes"].cpu(), (o["labels"] - 1).cpu().numpy()
                gc = (t["labels"] - 1).numpy()
                stats["tp"].append(tp_matrix(pb, pc, t["boxes"], gc))
                stats["conf"].append(o["scores"].cpu().numpy())
                stats["pred_cls"].append(pc)
                stats["target_cls"].append(gc)
    return metrics(stats), 1000 * elapsed / max(count, 1)


def run_ssd(merged: Path, out: Path, cfg: dict, device: str) -> dict:
    import torch
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large

    torch.manual_seed(cfg["seed"])
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=MobileNet_V3_Large_Weights.DEFAULT,
                                          num_classes=len(CLASS_OF) + 1, score_thresh=0.001,
                                          detections_per_img=100).to(device)
    train, val = loader(merged, "train", True, 32), loader(merged, "val", False, 32)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01, momentum=0.9, weight_decay=4e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best, best_epoch, t0 = -1.0, 0, time.time()
    (out / "weights").mkdir(parents=True, exist_ok=True)
    for epoch in range(cfg["epochs"]):
        model.train()
        for xs, ts in train:
            xs = [x.to(device) for x in xs]
            ts = [{k: v.to(device) for k, v in t.items()} for t in ts]
            with torch.autocast(device, enabled=device == "cuda"):
                loss = sum(model(xs, ts).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        score = evaluate(model, val, device)[0]["mAP50_95"]
        print(f"{SSD_NAME} tur {epoch + 1}: val mAP50-95 {score:.3f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out / "weights" / f"{SSD_NAME}.pt")
        elif epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(torch.load(out / "weights" / f"{SSD_NAME}.pt"))
    row = {"egitim_dakika": round((time.time() - t0) / 60, 1), "en_iyi_tur": best_epoch + 1,
           "parametre_milyon": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
           "boyut_mb_fp32": round(sum(p.numel() for p in model.parameters()) * 4 / 1e6, 1)}
    for name in CLASS_OF:
        m, ms = evaluate(model, loader(merged, f"test_{name}", False, 8), device)
        row[f"{name}_testi"] = m | {"ms_gorsel": round(ms, 2)}
    return row


def main() -> None:
    import torch

    debug = bool(os.environ.get("ODQ_DEBUG"))
    cfg = DEBUG if debug else SETTINGS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not debug:
        raise SystemExit("GPU yok. Not defterinde Settings > Accelerator > GPU seçin.")
    here = Path(__file__).resolve().parent
    data, work = kc.find_data(), Path("/kaggle/temp/diger")
    out = Path("/kaggle/working/diger")
    shutil.rmtree(work, ignore_errors=True)
    merged = kc.build_merged(data, work, here / "karekod.pt", cfg)
    summary: dict = {"ayarlar": cfg, "modeller": {}}

    def save() -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        summary["modeller"][SSD_NAME] = run_ssd(merged, out, cfg, device)
    except Exception as error:  # noqa: BLE001  SSDLite hata verirse RT-DETR sürsün
        summary["modeller"][SSD_NAME] = {"hata": f"{type(error).__name__}: {error}"}
    save()

    kc.build_merged = lambda *_: merged  # kaggle_compare.run aynı birleşik veriyi yeniden kurmasın
    kc.MODELS = ["rtdetr-l.pt"]
    summary["modeller"] |= kc.run(data, work, out, cfg | {"batch": 16}, here / "karekod.pt")["modeller"]
    save()
    shutil.make_archive("/kaggle/working/diger", "zip", out)
    print("BİTTİ: /kaggle/working/diger.zip")


if __name__ == "__main__":
    main()
