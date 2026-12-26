"""Kaggle'da model karşılaştırması: aynı veri, aynı ayarlar, farklı YOLO modelleri.

Kaggle not defterinde (GPU ve İnternet açık; hem veri hem betik veri setleri eklenmiş):

    !pip install -q ultralytics
    import glob; betik = glob.glob('/kaggle/input/**/kaggle_compare.py', recursive=True)[0]
    !python {betik}

Birleşik veri, kaggle_train.py ile aynı kuralla kurulur: ilaç kutusu görüntülerine karekod modelinin
(karekod.pt, betikle birlikte gelir) bulduğu karekodlar eklenir; test kümelerine model etiketi eklenmez.
Önce bütün modellerle kısa bir deneme turu çalışır (indirme, eğitim, dışa aktarma hatası hemen çıksın),
sonra gerçek eğitim. Her model ayrı korunur; biri hata verirse diğerlerine devam edilir.
Çıktı: /kaggle/working/karsilastirma ve karsilastirma.zip (ozet.json, her model için .pt ve .tflite).
"""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from kaggle_train import AUGMENT, CLASS_OF, DEBUG, NAMES, SETTINGS, combined_labels, images, label_of, link, write_yaml

MODELS = ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov10n.pt", "yolo26n.pt"]


def find_data() -> Path:
    """Yalnız düzeltilmiş (v2) veri setini kabul eder: rapor.json içinde kutu için "ilac_gruplari" vardır.
    Eski sürümde yoktur (kutu testi videonun kareleriydi, karekod setine yanlış kutu etiketi eklenmişti)."""
    found = []
    for hit in glob.glob("/kaggle/input/**/kutu/images/train", recursive=True):
        root = Path(hit).parents[2]
        report = root / "rapor.json"
        is_v2 = report.exists() and "ilac_gruplari" in json.loads(report.read_text(encoding="utf-8")).get("kutu", {})
        found.append((root, is_v2))
    print("Bulunan veri setleri:", [(str(r), "v2" if v else "ESKİ") for r, v in found], flush=True)
    for root, is_v2 in found:
        if is_v2:
            print("Kullanılan veri:", root, flush=True)
            return root
    raise SystemExit("Düzeltilmiş (v2) veri seti bulunamadı: not defterine ilac-data-v2'yi ekleyin, eskisini kaldırın.")


def build_merged(data: Path, work: Path, helper: Path, cfg: dict) -> Path:
    from ultralytics import YOLO

    merged, limit = work / "birlesik", cfg.get("limit")
    model = YOLO(str(helper))
    for name, cls in CLASS_OF.items():
        for split in ("train", "val", "test"):
            batch = images(data / name, split, limit)
            pseudo: dict[str, list] = {}
            if split != "test" and name == "kutu":
                for i in range(0, len(batch), 32):
                    chunk = batch[i:i + 32]
                    found = model.predict([str(p) for p in chunk], conf=cfg["pseudo_conf"], imgsz=cfg["imgsz"],
                                          device=0, verbose=False)
                    for image, r in zip(chunk, found):
                        pseudo[image.name] = [(CLASS_OF["karekod"], box) for box in r.boxes.xywhn.tolist()]
            for image in batch:
                folder = f"{split}_{name}" if split == "test" else split
                link(image, merged / "images" / folder / f"{name}_{image.name}")
                target = merged / "labels" / folder / f"{name}_{image.stem}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(combined_labels(label_of(data / name, split, image), cls,
                                                  pseudo.get(image.name, [])), encoding="utf-8")
    return merged


def export_tflite(weight: Path, work: Path, out: Path, cfg: dict, stem: str) -> str:
    from ultralytics import YOLO

    onnx = Path(YOLO(str(weight)).export(format="onnx", imgsz=cfg["imgsz"], opset=17, simplify=True))
    folder = work / "tflite" / stem
    subprocess.run([sys.executable, "-m", "onnx2tf", "-i", str(onnx), "-o", str(folder), "-osd", "-nuo",
                    "-odrqt", "-tb", "tf_converter"], check=True)
    tflite = next(folder.glob("*_dynamic_range_quant.tflite"))
    (out / "tflite").mkdir(parents=True, exist_ok=True)
    shutil.copy2(tflite, out / "tflite" / f"{stem}.tflite")
    return f"{tflite.stat().st_size / 1e6:.1f} MB"


def run(data: Path, work: Path, out: Path, cfg: dict, helper: Path) -> dict:
    from ultralytics import YOLO, __version__

    merged = build_merged(data, work, helper, cfg)
    base = {"train": "images/train", "val": "images/val"}
    yamls = {name: write_yaml(work / f"{name}.yaml", merged, NAMES, base | {"test": f"images/test_{name}"})
             for name in CLASS_OF}
    train_yaml = yamls["karekod"]
    summary: dict = {"ultralytics": __version__, "ayarlar": cfg, "modeller": {}}
    (out / "weights").mkdir(parents=True, exist_ok=True)

    for model_file in MODELS:
        stem, row = model_file.removesuffix(".pt"), {}
        summary["modeller"][stem] = row
        try:
            t0 = time.time()
            model = YOLO(model_file)
            model.train(data=str(train_yaml), project=str(out / "egitim"), name=stem, exist_ok=True, device=0,
                        imgsz=cfg["imgsz"], epochs=cfg["epochs"], patience=cfg["patience"], batch=cfg["batch"],
                        seed=cfg["seed"], **AUGMENT)
            best = out / "weights" / f"{stem}.pt"
            shutil.copy2(model.trainer.best, best)
            row["egitim_dakika"] = round((time.time() - t0) / 60, 1)
            params = sum(p.numel() for p in YOLO(str(best)).model.parameters())
            row["parametre_milyon"] = round(params / 1e6, 2)
            for name, yaml in yamls.items():
                m = YOLO(str(best)).val(data=str(yaml), split="test", imgsz=cfg["imgsz"], device=0,
                                        project=str(out / "test"), name=f"{stem}_{name}", exist_ok=True)
                row[f"{name}_testi"] = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                                         "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                                         "ms_gorsel": round(float(m.speed["inference"]), 2)}
            row["tflite"] = export_tflite(best, work, out, cfg, stem)
        except Exception as error:  # bir model hata verirse diğerleri sürsün
            row["hata"] = f"{type(error).__name__}: {error}"
        (out / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def make_charts(summary: dict, out: Path, device: str = "ekran kartı") -> None:
    """Karşılaştırma grafikleri (hocaya gösterilecek): doğruluk, hız, boyut, doğruluk-hız dengesi."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = {n: r for n, r in summary["modeller"].items() if "kutu_testi" in r and "karekod_testi" in r}
    if not ok:
        return
    names = list(ok)
    x = range(len(names))
    colors = ["#1F5FAD", "#F2C230", "#7B8794", "#5B8FD0", "#C98A00"]
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

    def grouped(ax, key, title):
        for i, (test, label) in enumerate((("kutu_testi", "İlaç kutusu testi"), ("karekod_testi", "Karekod testi"))):
            vals = [ok[n][test][key] * 100 for n in names]
            bars = ax.bar([p + (i - 0.5) * 0.38 for p in x], vals, 0.38, label=label, color=colors[i])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=9)
        ax.set_xticks(list(x), names)
        ax.set_ylabel("%")
        ax.set_title(title)
        ax.set_ylim(min(60, min(ok[n][t][key] * 100 for n in names for t in ("kutu_testi", "karekod_testi")) - 5), 112)
        ax.legend(frameon=False, fontsize=9, ncols=2, loc="upper center")

    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    grouped(axs[0][0], "mAP50", "Doğruluk: mAP50 (yüksek iyi)")
    grouped(axs[0][1], "mAP50_95", "Doğruluk: mAP50-95 (yüksek iyi)")
    gpu = [(ok[n]["kutu_testi"]["ms_gorsel"] + ok[n]["karekod_testi"]["ms_gorsel"]) / 2 for n in names]
    axs[1][0].bar(list(x), gpu, color=colors[: len(names)])
    for p, v in zip(x, gpu):
        axs[1][0].text(p, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axs[1][0].set(xticks=list(x), xticklabels=names, ylabel="ms / görüntü", title=f"Hız: tahmin süresi, {device} (düşük iyi)")
    params = [ok[n]["parametre_milyon"] for n in names]
    axs[1][1].bar(list(x), params, color=colors[: len(names)])
    for p, v in zip(x, params):
        axs[1][1].text(p, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axs[1][1].set(xticks=list(x), xticklabels=names, ylabel="milyon", title="Boyut: parametre sayısı (düşük iyi)")
    fig.suptitle("Model karşılaştırması (aynı veri, aynı ayarlar, test kümesi)", fontsize=16)
    fig.tight_layout()
    fig.savefig(out / "karsilastirma_grafik.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    acc = [(ok[n]["kutu_testi"]["mAP50_95"] + ok[n]["karekod_testi"]["mAP50_95"]) * 50 for n in names]
    for n, g, a, c in zip(names, gpu, acc, colors):
        ax.scatter(g, a, s=160, color=c)
        ax.annotate(n, (g, a), textcoords="offset points", xytext=(8, 6))
    ax.set(xlabel=f"Tahmin süresi (ms / görüntü, {device}): solda olan daha hızlı",
           ylabel="Ortalama mAP50-95 (%): üstte olan daha doğru", title="Doğruluk ve hız dengesi")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "dogruluk_hiz_dengesi.png", dpi=150)
    plt.close(fig)


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("GPU yok. Not defterinde Settings > Accelerator > GPU seçin.")
    data, work = find_data(), Path("/kaggle/temp")
    helper = Path(__file__).resolve().parent / "karekod.pt"

    print("=== DENEME TURU (her model için kısa) ===", flush=True)
    shutil.rmtree(work / "deneme", ignore_errors=True)
    probe = run(data, work / "deneme", work / "deneme" / "sonuc", DEBUG, helper)
    for name, row in probe["modeller"].items():
        print(f"  {name}: {'HATA ' + row['hata'] if 'hata' in row else 'tamam, tflite ' + row.get('tflite', '?')}", flush=True)

    print("=== GERÇEK EĞİTİM ===", flush=True)
    shutil.rmtree(work / "tam", ignore_errors=True)
    out = Path("/kaggle/working/karsilastirma")
    summary = run(data, work / "tam", out, SETTINGS, helper)
    try:
        make_charts(summary, out)
    except Exception as error:  # grafik hatası eğitim sonuçlarını kaybettirmesin
        print("Grafik çizilemedi:", error)
    shutil.make_archive("/kaggle/working/karsilastirma", "zip", out)
    print("BİTTİ: /kaggle/working/karsilastirma.zip")


if __name__ == "__main__":
    main()
