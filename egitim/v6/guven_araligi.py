"""Test kümelerinde güven aralığı (Kaggle'da çalışır, GPU gerekmez).

Birleşik modeli (birlesik.pt) BarBeR (karekod) ve MedicineBoxes (kutu) test görüntülerinde Ultralytics `val` ile
ölçer. Aynı çalışmada görüntü başına tutulan istatistikler (tp, güven, sınıf) üzerinde görüntü bazlı bootstrap
yapar: kesinlik, duyarlılık, mAP50 ve mAP50-95 için %95 aralık (1000 tekrar, tohum 42, yüzdelik).
Nokta değerleri raporlardaki test sonuçlarıyla aynı hesaptır (aynı ayarlar: imgsz 416, varsayılan eşikler).

Kaggle not defterinde (İnternet gerekmez):

    !pip install -q ultralytics
    import glob; betik = glob.glob('/kaggle/input/**/guven_araligi.py', recursive=True)[0]
    !python {betik}

Veri: eğitimde kullanılan paket (karekod/ ve kutu/ klasörleri) not defterine ekli olmalı. Ağırlık: birlesik.pt, betiğin
yanında veya /kaggle/input altında. Çıktı: /kaggle/working/guven_araligi.json
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np

IMGSZ = 416
BOOTSTRAP = 1000
SEED = 42
NAMES = ["ilac_kutusu", "karekod"]
SETS = {"kutu": 0, "karekod": 1}  # kaynak klasör -> birleşik modeldeki sınıf
# belgeler/v6-sonuclari/ozet.json: precision, recall, mAP50, mAP50_95
OFFICIAL = {"kutu": (0.9239408183768637, 0.9473684210526315, 0.9671834924284406, 0.7422755146063291),
            "karekod": (0.9909816644080962, 0.9555269982391723, 0.9639838971800968, 0.8431572263515449)}
KEYS = ("kesinlik", "duyarlilik", "mAP50", "mAP50_95")


def find_data(here: Path, inputs: Path = Path("/kaggle/input")) -> Path:
    for base in (here, inputs):
        for found in sorted(base.rglob("karekod")):
            if (found / "images" / "test").is_dir() and (found.parent / "kutu" / "images" / "test").is_dir():
                return found.parent
    raise SystemExit("Veri klasörleri (karekod, kutu) bulunamadı: veri setini not defterine ekleyin.")


def find_weight(here: Path, inputs: Path = Path("/kaggle/input")) -> Path:
    for base in (here, inputs):
        for found in sorted(base.rglob("birlesik.pt")):
            return found
    raise SystemExit("birlesik.pt bulunamadı.")


def relabel(source: Path, target: Path, cls: int) -> Path:
    """Test görüntülerini ve etiketlerini (sınıf numarası birleşik modele çevrilmiş) target altına koyar."""
    for sub in ("images", "labels"):
        (target / sub / "test").mkdir(parents=True, exist_ok=True)
    for image in sorted((source / "images" / "test").glob("*.jpg")):
        shutil.copy2(image, target / "images" / "test" / image.name)
        rows = (source / "labels" / "test" / f"{image.stem}.txt").read_text(encoding="utf-8").splitlines()
        text = "\n".join(" ".join([str(cls), *row.split()[1:]]) for row in rows if row.strip())
        (target / "labels" / "test" / f"{image.stem}.txt").write_text(text, encoding="utf-8")
    yaml = target / "data.yaml"
    body = "".join(f"{k}: images/test\n" for k in ("train", "val", "test"))
    yaml.write_text(f"path: {target.as_posix()}\n{body}nc: 2\nnames: {json.dumps(NAMES)}\n",
                    encoding="utf-8")
    return yaml


def score(per_image: dict[str, list], pick: np.ndarray) -> tuple[float, float, float, float]:
    """Seçilen görüntülerin (tekrarlı olabilir) istatistiklerinden Ultralytics ile aynı ölçüler."""
    from ultralytics.utils.metrics import ap_per_class

    def cat(key: str) -> np.ndarray:
        return np.concatenate([per_image[key][i] for i in pick], 0)

    _, _, p, r, _, ap, *_ = ap_per_class(cat("tp"), cat("conf"), cat("pred_cls"), cat("target_cls"))
    return float(p[0]), float(r[0]), float(ap[0, 0]), float(ap[0].mean())


def bootstrap(per_image: dict[str, list], repeats: int, seed: int) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(per_image["conf"])
    draws = np.array([score(per_image, rng.integers(0, n, n)) for _ in range(repeats)])
    return {k: [float(np.percentile(draws[:, i], q)) for q in (2.5, 97.5)] for i, k in enumerate(KEYS)}


def measure(model, yaml: Path) -> tuple[dict[str, list], tuple[float, ...]]:
    """val çalıştırır; görüntü başına istatistikleri (get_stats onları siler) ve resmi ölçüleri döndürür."""
    from ultralytics.models.yolo.detect import DetectionValidator

    class Keep(DetectionValidator):
        kept: ClassVar[dict[str, list]] = {}

        def get_stats(self):
            Keep.kept = {k: list(v) for k, v in self.metrics.stats.items()}
            return super().get_stats()

    m = model.val(data=str(yaml), split="test", imgsz=IMGSZ, validator=Keep, plots=False, verbose=False)
    return Keep.kept, (float(m.box.mp), float(m.box.mr), float(m.box.map50), float(m.box.map))


def main(out: Path | None = None) -> None:
    from ultralytics import YOLO, __version__

    here = Path(__file__).resolve().parent
    data, weight = find_data(here), find_weight(here)
    work = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("guven_gecici")
    model = YOLO(str(weight))
    result: dict = {"ultralytics": __version__, "agirlik": str(weight), "tekrar": BOOTSTRAP, "tohum": SEED}
    for name, cls in SETS.items():
        per_image, official = measure(model, relabel(data / name, work / name, cls))
        n = len(per_image["conf"])
        point = score(per_image, np.arange(n))
        result[name] = {"goruntu": n, "gercek_kutu": int(sum(len(t) for t in per_image["target_cls"])),
                        "nokta": dict(zip(KEYS, point)), "bu_kosuda_ultralytics": dict(zip(KEYS, official)),
                        "ozet_json": dict(zip(KEYS, OFFICIAL[name])),
                        "aralik_95": bootstrap(per_image, BOOTSTRAP, SEED)}
        print(name, json.dumps(result[name], indent=1), flush=True)
    out = out or (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("."))
    (out / "guven_araligi.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Yazıldı:", out / "guven_araligi.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
