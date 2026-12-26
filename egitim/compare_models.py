"""Kaggle'da eğitilmiş karşılaştırma modellerini bu bilgisayarda test eder ve grafik çizer (yeniden eğitim yok).

    python compare_models.py --weights <karsilastirma>/weights --data <ilac-data> --out <klasör>

Test kümeleri eğitimdekiyle aynı kurala göre kurulur (yalnız insan etiketi; kutu = 0, karekod = 1).
Hız, bu bilgisayarın işlemcisinde tek görüntü tahminidir: telefon hızı DEĞİL, modellerin birbirine kıyası.
Gerekenler: ultralytics (ayrı bir sanal ortamda).
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kaggle_compare import make_charts  # noqa: E402
from kaggle_train import CLASS_OF, NAMES, combined_labels, images, label_of, write_yaml  # noqa: E402


def build_tests(data: Path, work: Path) -> dict[str, Path]:
    yamls = {}
    for name, cls in CLASS_OF.items():
        folder = f"test_{name}"
        for image in images(data / name, "test", None):
            target = work / "images" / folder / image.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
            label = work / "labels" / folder / f"{image.stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(combined_labels(label_of(data / name, "test", image), cls, []), encoding="utf-8")
        splits = {split: f"images/{folder}" for split in ("train", "val", "test")}
        yamls[name] = write_yaml(work / f"{name}.yaml", work, NAMES, splits)
    return yamls


def latency_ms(weights: list[Path], rounds: int = 5, repeats: int = 12) -> dict[str, float]:
    """Aynı 416x416 girdiyle tek görüntü tahmin süresi. Modeller dönüşümlü ölçülür, medyan alınır:
    bilgisayarın anlık yükü tek bir modele yazılmasın."""
    import torch
    from ultralytics import YOLO

    nets = {w.stem: YOLO(str(w)).model.fuse().eval() for w in weights}
    x = torch.rand(1, 3, 416, 416, generator=torch.Generator().manual_seed(0))
    times: dict[str, list[float]] = {name: [] for name in nets}
    with torch.inference_mode():
        for r in range(rounds + 1):  # ilk tur ısınma
            for name, net in nets.items():
                for _ in range(repeats):
                    start = time.perf_counter()
                    net(x)
                    if r:
                        times[name].append((time.perf_counter() - start) * 1000)
    return {name: round(statistics.median(v), 1) for name, v in times.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from ultralytics import YOLO

    out = args.out.resolve()
    yamls = build_tests(args.data, out / "work")
    summary: dict = {"hiz": "bilgisayar islemcisi, tek goruntu", "modeller": {}}
    for weight in sorted(args.weights.glob("*.pt")):
        row: dict = {}
        summary["modeller"][weight.stem] = row
        net = YOLO(str(weight)).model
        row["parametre_milyon"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
        row["dosya_mb"] = round(weight.stat().st_size / 1e6, 1)
        for name, yaml in yamls.items():
            m = YOLO(str(weight)).val(data=str(yaml), split="test", imgsz=416, device="cpu", batch=1,
                                      project=str(out / "val"), name=f"{weight.stem}_{name}", exist_ok=True,
                                      verbose=False)
            row[f"{name}_testi"] = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                                    "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                                    "ms_gorsel": round(float(m.speed["inference"]), 1)}
        (out / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(weight.stem, json.dumps(row), flush=True)
    for name, ms in latency_ms(sorted(args.weights.glob("*.pt"))).items():
        for test in CLASS_OF:
            summary["modeller"][name][f"{test}_testi"]["ms_gorsel"] = ms
        print(name, "hiz_ms", ms, flush=True)
    (out / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    make_charts(summary, out, device="bilgisayar işlemcisi")
    print("grafikler:", out)


if __name__ == "__main__":
    main()
