"""Ön işleme denemesi, açık veri setlerinin test kümelerinde (Kaggle'da çalışır, GPU gerekmez).

Aynı birleşik model (birlesik.pt, yeniden eğitilmez), BarBeR (karekod) ve MedicineBoxes (kutu) test görüntülerinin
ham ve işlenmiş hâlleriyle ölçülür: CLAHE, histogram eşitleme, keskinleştirme. Her biri için Ultralytics `val`
ölçüleri (kesinlik, duyarlılık, mAP50, mAP50-95), %95 bootstrap aralığı ve HAM'a göre eşli fark aralığı
(aynı görüntüler, aynı yeniden örnekleme) yazılır. Fark aralığı 0'ı içeriyorsa fark gürültüden ayırt edilemez.

Kaggle not defterinde (İnternet gerekmez; veri paketi ve bu dosyayı içeren veri seti ekli olmalı):

    !pip install -q ultralytics
    import glob; betik = glob.glob('/kaggle/input/**/onisleme_kaggle.py', recursive=True)[0]
    !python {betik}

Çıktı: /kaggle/working/onisleme.json. Aynı klasörde guven_araligi.py ve birlesik.pt bulunmalıdır.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guven_araligi as g  # find_data, find_weight, relabel, measure, score, KEYS

REPEATS = 1000
SEED = 42


def ham(rgb: np.ndarray) -> np.ndarray:
    return rgb


def clahe(rgb: np.ndarray) -> np.ndarray:
    import cv2
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def histeq(rgb: np.ndarray) -> np.ndarray:
    import cv2
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def keskin(rgb: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.addWeighted(rgb, 1.5, cv2.GaussianBlur(rgb, (0, 0), 3), -0.5, 0)


VARIANTS = {"ham": ham, "clahe": clahe, "hist_esitleme": histeq, "keskinlestirme": keskin}


def isle(klasor: Path, fn) -> None:
    """images/test altındaki her görüntüyü işler; kayıpsız PNG yazar (yeniden JPEG sıkıştırması yok)."""
    import cv2
    for jpg in sorted((klasor / "images" / "test").glob("*.jpg")):
        rgb = cv2.cvtColor(cv2.imread(str(jpg)), cv2.COLOR_BGR2RGB)
        cv2.imwrite(str(jpg.with_suffix(".png")), cv2.cvtColor(fn(rgb), cv2.COLOR_RGB2BGR))
        jpg.unlink()


def paired(ham_stats: dict, other: dict, repeats: int, seed: int) -> dict[str, list[float]]:
    """Aynı görüntü örneklemiyle (işlenmiş - ham) fark için %95 yüzdelik aralığı."""
    rng = np.random.default_rng(seed)
    n = len(ham_stats["conf"])
    diffs = []
    for _ in range(repeats):
        pick = rng.integers(0, n, n)
        diffs.append(np.array(g.score(other, pick)) - np.array(g.score(ham_stats, pick)))
    diffs = np.array(diffs)
    return {k: np.percentile(diffs[:, i], [2.5, 97.5]).round(4).tolist() for i, k in enumerate(g.KEYS)}


def main(out: Path | None = None, repeats: int = REPEATS) -> None:
    from ultralytics import YOLO, __version__

    here = Path(__file__).resolve().parent
    data, weight = g.find_data(here), g.find_weight(here)
    work = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("onisleme_gecici")
    model = YOLO(str(weight))
    result: dict = {"ultralytics": __version__, "agirlik": str(weight), "tekrar": repeats, "tohum": SEED}
    for name, cls in g.SETS.items():
        stats, rows = {}, {}
        for variant, fn in VARIANTS.items():
            yaml = g.relabel(data / name, work / f"{name}_{variant}", cls)
            isle(work / f"{name}_{variant}", fn)
            stats[variant], official = g.measure(model, yaml)
            point = g.score(stats[variant], np.arange(len(stats[variant]["conf"])))
            rows[variant] = {"nokta": dict(zip(g.KEYS, point)), "bu_kosuda_ultralytics": dict(zip(g.KEYS, official)),
                             "aralik_95": g.bootstrap(stats[variant], repeats, SEED)}
            if variant != "ham":
                rows[variant]["ham_a_gore_fark_95"] = paired(stats["ham"], stats[variant], repeats, SEED)
            print(name, variant, json.dumps(rows[variant]["nokta"]), flush=True)
        result[name] = {"goruntu": len(stats["ham"]["conf"]), **rows}
    out = out or (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("."))
    (out / "onisleme.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Yazıldı:", out / "onisleme.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
