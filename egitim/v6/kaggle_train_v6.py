"""Kaggle'da eğitim: iki ayrı model -> kutu setine karekod etiketi ekleme -> tek birleşik model -> TFLite.

Kaggle not defterinde (GPU ve İnternet açık):

    !pip install -q ultralytics
    import glob; betik = glob.glob('/kaggle/input/**/kaggle_train_v6.py', recursive=True)[0]
    !python {betik}

Önce birkaç dakikalık bir deneme turu bütün adımları çalıştırır (hata varsa saatler sonra değil hemen
çıkar), ardından gerçek eğitim başlar. Çıktı: /kaggle/working/sonuc ve sonuc.zip

İlaç olmayan gerçek fotoğraflar (market ambalajları: Freiburg Groceries; günlük sahneler: COCO val2017) birleşik
modele boş etiketle ("burada kutu yok") eklenir; betik bunları kendisi indirir.
v3: ilaç olmayan KUTULAR da eklenir (Open Images V7 doğrulama+test: karton kutu, kulaklık, kozmetik vb.;
görseller CC BY 2.0, etiketler CC BY 4.0). Betiğin yanında onceki.pt varsa uygulamadaki model aynı testle kıyaslanır. Veri klasörleri betiğin
yanında yoksa /kaggle/input altında aranır.
v4: Grocery Store Dataset'in yalnız Packages (karton ambalaj; MIT lisansı) fotoğrafları da olumsuz örnek olur ve
Open Images sınıfları dengeli seçilir.

v5: betiğin yanındaki benim/ klasöründe kendi telefon fotoğrafları vardır. benim/*/train eğitime girer
(OWN_REPEAT kez), benim/*/test eğitime ve model seçimine HİÇ girmez; yalnız en sonda ölçülür (ozet.json: benim_testi).
Aynı ürünün bütün fotoğrafları tek bölmededir.
v6: benim/*/test2 yeni zeminlerde ve elde çekilmiş, eğitimde olmayan iki ilaçtır (ozet.json: benim_testi2).

Birleşik modelde sınıf sırası: 0 = ilac_kutusu, 1 = karekod.
Test kümelerine model üretimi (sözde) etiket HİÇ eklenmez; testte yalnız insan etiketi vardır.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAMES = ["ilac_kutusu", "karekod"]
CLASS_OF = {"kutu": 0, "karekod": 1}  # veri seti klasörü -> birleşik sınıf numarası
SETTINGS = dict(imgsz=416, epochs=100, patience=20, batch=64, pseudo_conf=0.6, seed=42)
DEBUG = dict(imgsz=416, epochs=1, patience=1, batch=8, pseudo_conf=0.6, seed=42, limit=24)
# Artırmalar; fliplr=0: kod ve yazılar ayna görüntüsüne dönmesin
AUGMENT = dict(hsv_v=0.5, hsv_s=0.6, degrees=15, perspective=0.0005, scale=0.5, fliplr=0.0, mosaic=1.0)


# İlaç olmayan görüntüler: ad -> (arşiv adresi, görüntü uzantısı)
NEGATIVE_SOURCES = {
    "market": ("http://aisdatasets.informatik.uni-freiburg.de/freiburg_groceries_dataset/"
               "freiburg_groceries_dataset.tar.gz", "*.png"),
    "coco": ("http://images.cocodataset.org/zips/val2017.zip", "*.jpg"),
}
NEGATIVES = {"train": 150, "val": 30, "test": 75}  # her kaynaktan
BOX_NEGATIVES = {"train": 500, "val": 70, "test": 150}  # ilaç olmayan kutular (Open Images)
# Telefonla markette çekilmiş süt, meyve suyu, yoğurt ambalajları (meyve ve sebze alınmaz)
GROCERY_URL = "https://github.com/marcusklasson/GroceryStoreDataset/archive/refs/heads/master.zip"
GROCERY_NEGATIVES = {"train": 350, "val": 50, "test": 75}
# Open Images sınıf kodları; her sınıftan olabildiğince eşit sayıda seçilir
BOX_CLASSES = {"/m/025dyy": "Box", "/m/01b7fy": "Headphones", "/m/050k8": "Mobile phone", "/m/014trl": "Cosmetics",
               "/m/0p833": "Perfume", "/m/020lf": "Computer mouse", "/m/0qjjc": "Remote control"}
OPEN_IMAGES_BOXES = "https://storage.googleapis.com/openimages/v5/{}-annotations-bbox.csv"
OPEN_IMAGES_FILE = "https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg"


def split_negatives(found: list[Path], counts: dict[str, int], seed: int) -> dict[str, list[Path]]:
    """Tekrarsız örnekleme: bir görüntü yalnız tek bölmeye girer."""
    if len(found) < sum(counts.values()):
        raise SystemExit(f"Yeterli olumsuz görüntü yok: {len(found)}")
    pool = random.Random(seed).sample(sorted(found), sum(counts.values()))
    out, start = {}, 0
    for split, n in counts.items():
        out[split] = pool[start:start + n]
        start += n
    return out


def fetch(name: str, url: str, pattern: str, cache: Path) -> list[Path]:
    folder = cache / name
    if not (folder / "tamam").exists():
        folder.mkdir(parents=True, exist_ok=True)
        archive = cache / url.rsplit("/", 1)[-1]
        print(f"İndiriliyor: {url}", flush=True)
        urllib.request.urlretrieve(url, archive)
        shutil.unpack_archive(archive, folder)
        archive.unlink()
        (folder / "tamam").touch()
    return [p for p in folder.rglob(pattern) if not p.name.startswith(".")]


def pick_images(rows, wanted: int, seed: int) -> list[tuple[str, str]]:
    """rows: (bölme, görüntü, sınıf kodu). Sınıflardan sırayla birer tane: bol sınıf diğerlerinin yerini alamaz."""
    found: dict[str, set] = {code: set() for code in BOX_CLASSES}
    for split, image, label in rows:
        if label in found:
            found[label].add((split, image))
    rng = random.Random(seed)
    pools = {code: rng.sample(sorted(items), len(items)) for code, items in found.items()}
    chosen: dict[tuple[str, str], str] = {}
    while len(chosen) < wanted and any(pools.values()):
        for code, pool in pools.items():
            while pool and pool[-1] in chosen:
                pool.pop()
            if pool and len(chosen) < wanted:
                chosen[pool.pop()] = BOX_CLASSES[code]
    names = list(chosen.values())
    print("Open Images seçimi:", {n: names.count(n) for n in BOX_CLASSES.values()}, flush=True)
    out = list(chosen)
    rng.shuffle(out)
    return out


def grocery_packages(found: list[Path]) -> list[Path]:
    """Yalnız dataset/<bölme>/Packages/... fotoğrafları (ikon çizimleri, meyve ve sebze değil)."""
    return [p for p in found if "dataset" in p.parts and "Packages" in p.parts]


def fetch_boxes(cache: Path, wanted: int, seed: int) -> list[Path]:
    folder = cache / "kutular"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("validation", "test"):
        table = cache / f"{split}-bbox.csv"
        if not table.exists():
            print(f"İndiriliyor: Open Images {split} etiketleri", flush=True)
            urllib.request.urlretrieve(OPEN_IMAGES_BOXES.format(split), table)
        with table.open(encoding="utf-8") as f:
            rows += [(split, r["ImageID"], r["LabelName"]) for r in csv.DictReader(f) if r["LabelName"] in BOX_CLASSES]

    def one(item):
        split, image = item
        target = folder / f"{image}.jpg"
        if not target.exists():
            try:
                urllib.request.urlretrieve(OPEN_IMAGES_FILE.format(split, image), target)
            except OSError as error:
                target.unlink(missing_ok=True)
                print(f"Atlandı: {image} ({error})")
                return None
        return target

    chosen = pick_images(rows, wanted, seed)
    print(f"İlaç olmayan kutu görüntüsü indiriliyor: {len(chosen)}", flush=True)
    with ThreadPoolExecutor(16) as pool:
        return [p for p in pool.map(one, chosen) if p]


def add_negatives(merged: Path, cache: Path, cfg: dict) -> dict[str, list[Path]]:
    """Eğitim ve doğrulamaya boş etiketli görüntü ekler; yanlış alarm ölçümü için ayrılan testleri kaynağa göre döndürür."""
    test: dict[str, list[Path]] = {}
    limit = cfg.get("limit")

    def counts_of(wanted: dict[str, int]) -> dict[str, int]:
        return {split: min(n, limit or n) for split, n in wanted.items()}

    sources = {name: (fetch(name, url, pattern, cache), counts_of(NEGATIVES))
               for name, (url, pattern) in NEGATIVE_SOURCES.items()}
    counts = counts_of(BOX_NEGATIVES)
    found = fetch_boxes(cache, sum(counts.values()), cfg["seed"])
    if len(found) < sum(counts.values()):  # yetmiyorsa her bölme aynı oranda küçülür
        counts = {split: n * len(found) // sum(counts.values()) for split, n in counts.items()}
    sources["kutular"] = (found, counts)
    grocery = grocery_packages(fetch("grocery", GROCERY_URL, "*.jpg", cache))
    sources["karton"] = (grocery, counts_of(GROCERY_NEGATIVES))

    for name, (found, counts) in sources.items():
        for split, batch in split_negatives(found, counts, cfg["seed"]).items():
            folder = "test_olumsuz" if split == "test" else split
            for i, image in enumerate(batch):  # aynı ad farklı klasörlerde tekrar edebilir
                target = merged / "images" / folder / f"yok_{name}_{i}_{image.name}"
                link(image, target)
                label = merged / "labels" / folder / f"{target.stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("", encoding="utf-8")
                if split == "test":
                    test.setdefault(name, []).append(target)
    return test


OWN_REPEAT = 5  # 126 fotoğraf binlercesinin yanında kaybolmasın


def add_own(own: Path, merged: Path, repeat: int, karekods) -> int:
    """Kendi eğitim fotoğraflarını ekler. İlaç fotoğrafındaki karekodları karekod modeli işaretler."""
    found = images(own, "train", None)
    medicine = [p for p in found if label_of(own, "train", p).strip()]
    pseudo = karekods(medicine) if medicine else {}
    for image in found:
        text = combined_labels(label_of(own, "train", image), 0, pseudo.get(image.name, []))
        for i in range(repeat):
            link(image, merged / "images" / "train" / f"{image.stem}_t{i}.jpg")
            (merged / "labels" / "train" / f"{image.stem}_t{i}.txt").write_text(text, encoding="utf-8")
    return len(found) * repeat


def iou(a, b) -> float:
    """a, b: (cx, cy, w, h), görüntüye oranlı."""
    w = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    h = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    inter = max(w, 0) * max(h, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def own_score(rows) -> dict:
    """rows: (gerçek kutular, tahminler [(güven, kutu)]). Bulundu = en güvenli kutu doğru yerde (IoU >= 0.5)."""
    out = {"ilac_goruntu": sum(bool(t) for t, _ in rows), "ilac_degil_goruntu": sum(not t for t, _ in rows)}
    for threshold in (0.25, 0.4, 0.5):
        found = false = 0
        for truth, predicted in rows:
            kept = [p for p in predicted if p[0] >= threshold]
            if not kept:
                continue
            if truth:
                found += any(iou(max(kept)[1], t) >= 0.5 for t in truth)
            else:
                false += 1
        out[f"esik_{threshold}"] = {"bulunan_ilac": found, "yanlis_alarm": false}
    return out


def find_data(script_dir: Path, inputs: Path = Path("/kaggle/input")) -> Path:
    if (script_dir / "karekod" / "images").is_dir():
        return script_dir
    for found in sorted(inputs.rglob("karekod")):
        if (found / "images" / "train").is_dir() and (found.parent / "kutu" / "images").is_dir():
            return found.parent
    raise SystemExit("Veri klasörleri (karekod, kutu) bulunamadı: veri setini not defterine ekleyin.")


def combined_labels(own: str, own_class: int, pseudo: list[tuple[int, list[float]]]) -> str:
    """İnsan etiketleri yeni sınıf numarasıyla + diğer sınıf için model etiketleri.

    Model, setin kendi sınıfı için etiket EKLEYEMEZ: o sınıfta tek kaynak insan etiketidir.
    """
    lines = [" ".join([str(own_class), *row.split()[1:]]) for row in own.splitlines() if row.strip()]
    lines += [" ".join([str(c), *(f"{v:.6f}" for v in box)]) for c, box in pseudo if c != own_class]
    return "\n".join(lines)


def write_yaml(path: Path, root: Path, names: list[str], splits: dict[str, str]) -> Path:
    body = "".join(f"{k}: {v}\n" for k, v in splits.items())
    path.write_text(f"path: {root.as_posix()}\n{body}nc: {len(names)}\nnames: {json.dumps(names)}\n",
                    encoding="utf-8")
    return path


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def images(root: Path, split: str, limit: int | None) -> list[Path]:
    found = sorted((root / "images" / split).glob("*.jpg"))
    if not found:
        raise SystemExit(f"Görüntü bulunamadı: {root / 'images' / split}")
    return found[:limit]


def label_of(root: Path, split: str, image: Path) -> str:
    return (root / "labels" / split / f"{image.stem}.txt").read_text(encoding="utf-8")


def run(data: Path, work: Path, out: Path, cfg: dict) -> None:
    from ultralytics import YOLO, __version__

    limit = cfg.get("limit")
    weights = out / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    summary: dict = {"ultralytics": __version__, "ayarlar": cfg, "test": {}}

    def train(name: str, yaml: Path) -> Path:
        target = weights / f"{name}.pt"
        if not target.exists():
            model = YOLO("yolo11n.pt")
            model.train(data=str(yaml), project=str(out / "egitim"), name=name, exist_ok=True, device=0,
                        imgsz=cfg["imgsz"], epochs=cfg["epochs"], patience=cfg["patience"],
                        batch=cfg["batch"], seed=cfg["seed"], **AUGMENT)
            shutil.copy2(model.trainer.best, target)
        return target

    def test(label: str, weight: Path, yaml: Path) -> None:
        m = YOLO(str(weight)).val(data=str(yaml), split="test", imgsz=cfg["imgsz"], device=0,
                                  project=str(out / "test"), name=label, exist_ok=True)
        summary["test"][label] = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                                  "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}
        (out / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1) Her set için ayrı tek sınıflı model
    single: dict[str, Path] = {}
    for name, cls in CLASS_OF.items():
        root = work / "tek" / name
        for split in ("train", "val", "test"):
            for image in images(data / name, split, limit):
                link(image, root / "images" / split / image.name)
                target = root / "labels" / split / f"{image.stem}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(label_of(data / name, split, image), encoding="utf-8")
        yaml = write_yaml(work / f"{name}.yaml", root, [NAMES[cls]],
                          {s: f"images/{s}" for s in ("train", "val", "test")})
        single[name] = train(name, yaml)
        test(f"ayri_{name}", single[name], yaml)

    # 2) İlaç kutusu görüntülerindeki karekodları karekod modeliyle işaretle (yalnız train ve val).
    #    Tersi YAPILMAZ: yalnız kutu görmüş model, BarBeR'deki fiş ve kâğıtları da "ilaç kutusu" sanıyor.
    merged = work / "birlesik"
    added: dict[str, int] = {}
    for name, cls in CLASS_OF.items():
        other = "kutu" if name == "karekod" else "karekod"
        helper = YOLO(str(single["karekod"]))
        for split in ("train", "val", "test"):
            batch = images(data / name, split, limit)
            pseudo: dict[str, list] = {}
            if split != "test" and name == "kutu":
                for i in range(0, len(batch), 32):
                    chunk = batch[i:i + 32]
                    results = helper.predict([str(p) for p in chunk], conf=cfg["pseudo_conf"],
                                             imgsz=cfg["imgsz"], device=0, verbose=False)
                    for image, r in zip(chunk, results):
                        pseudo[image.name] = [(CLASS_OF[other], box) for box in r.boxes.xywhn.tolist()]
            added[f"{name}_{split}_eklenen_{other}"] = sum(map(len, pseudo.values()))
            for image in batch:
                folder = f"{split}_{name}" if split == "test" else split
                link(image, merged / "images" / folder / f"{name}_{image.name}")
                target = merged / "labels" / folder / f"{name}_{image.stem}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(combined_labels(label_of(data / name, split, image), cls,
                                                  pseudo.get(image.name, [])), encoding="utf-8")
    summary["sozde_etiket"] = added
    negative_test = add_negatives(merged, work.parent / "indirme", cfg)
    own = Path(__file__).resolve().parent / "benim"
    if not (own / "images" / "train").is_dir():
        raise SystemExit(f"Kendi fotoğraflar bulunamadı: {own}")

    def karekods(batch: list[Path]) -> dict:
        results = YOLO(str(single["karekod"])).predict([str(p) for p in batch], conf=cfg["pseudo_conf"],
                                                       imgsz=cfg["imgsz"], device=0, verbose=False)
        return {p.name: [(1, box) for box in r.boxes.xywhn.tolist()] for p, r in zip(batch, results)}

    summary["benim_egitim_kopyasi"] = add_own(own, merged, OWN_REPEAT, karekods)

    # 3) Telefona girecek tek model; her test kümesi ayrı ölçülür
    base = {"train": "images/train", "val": "images/val"}
    final_yaml = write_yaml(work / "birlesik.yaml", merged, NAMES, base | {"test": "images/test_karekod"})
    final = train("birlesik", final_yaml)
    for name in CLASS_OF:
        yaml = write_yaml(work / f"birlesik_{name}.yaml", merged, NAMES,
                          base | {"test": f"images/test_{name}"})
        test(f"birlesik_{name}_testi", final, yaml)
        # Hata analizi için tahmin çizilmiş test görüntüleri
        YOLO(str(final)).predict(str(merged / "images" / f"test_{name}"), save=True, imgsz=cfg["imgsz"],
                                 device=0, project=str(out / "tahminler"), name=name, exist_ok=True,
                                 verbose=False)

    # İlaç olmayan görüntülerde kaç yanlış "ilaç kutusu" var? Uygulama eşiği 0,50.
    models = {"olumsuz_orneksiz_kutu_modeli": single["kutu"], "yeni_model": final}
    previous = Path(__file__).resolve().parent / "onceki.pt"
    if previous.exists():
        models["uygulamadaki_onceki_model"] = previous
        test("onceki_model_kutu_testi", previous, work / "birlesik_kutu.yaml")
    summary["yanlis_alarm"] = {}
    for label, weight in models.items():
        model = YOLO(str(weight))
        for source, batch in negative_test.items():
            results = model.predict([str(p) for p in batch], conf=0.25, classes=[0],
                                    imgsz=cfg["imgsz"], device=0, verbose=False)
            best = [float(r.boxes.conf.max()) if len(r.boxes) else 0.0 for r in results]
            summary["yanlis_alarm"].setdefault(label, {})[source] = {
                "goruntu": len(best), **{f"esik_{t}": sum(b >= t for b in best) for t in (0.25, 0.4, 0.5)}}

    # Hiç eğitimde kullanılmayan kendi fotoğraflar (denemede de tamamı: hızlıdır)
    for split, key in (("test", "benim_testi"), ("test2", "benim_testi2")):
        batch = images(own, split, None)
        truth = [[tuple(map(float, line.split()[1:])) for line in label_of(own, split, p).splitlines()]
                 for p in batch]
        summary[key] = {}
        for label, weight in models.items():
            results = YOLO(str(weight)).predict([str(p) for p in batch], conf=0.25, classes=[0],
                                                imgsz=cfg["imgsz"], device=0, verbose=False)
            predicted = [list(zip(r.boxes.conf.tolist(), r.boxes.xywhn.tolist())) for r in results]
            summary[key][label] = own_score(list(zip(truth, predicted)))
        YOLO(str(final)).predict([str(p) for p in batch], save=True, conf=0.25, imgsz=cfg["imgsz"], device=0,
                                 project=str(out / "tahminler"), name=f"benim_{split}", exist_ok=True,
                                 verbose=False)

    # 4) Telefon biçimi (ONNX -> TFLite, dinamik aralık nicemleme)
    try:
        onnx = Path(YOLO(str(final)).export(format="onnx", imgsz=cfg["imgsz"], opset=17, simplify=True))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx2tf", "onnxslim", "onnxruntime",
                        "sng4onnx", "onnx_graphsurgeon", "tf_keras", "ai-edge-litert"], check=True)
        subprocess.run([sys.executable, "-m", "onnx2tf", "-i", str(onnx), "-o", str(work / "tflite"),
                        "-osd", "-nuo", "-odrqt", "-tb", "tf_converter"], check=True)
        tflite = work / "tflite" / f"{onnx.stem}_dynamic_range_quant.tflite"
        shutil.copy2(tflite, out / "karekod_yolo.tflite")
        summary["tflite"] = f"tamam ({tflite.stat().st_size / 1e6:.1f} MB)"
    except Exception as error:  # eğitim sonuçları dönüştürme hatasında kaybolmasın
        summary["tflite"] = f"BASARISIZ: {error}"
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    (out / "ozet.json").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    data = find_data(Path(__file__).resolve().parent)
    work = Path("/kaggle/temp")
    out = Path("/kaggle/working/sonuc")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("GPU yok. Not defterinde Settings > Accelerator > GPU seçin.")

    print("=== DENEME TURU (birkaç dakika) ===", flush=True)
    shutil.rmtree(work / "deneme", ignore_errors=True)
    run(data, work / "deneme", work / "deneme" / "sonuc", DEBUG)
    print("=== DENEME TURU BİTTİ. tflite:",
          json.loads((work / "deneme/sonuc/ozet.json").read_text(encoding="utf-8"))["tflite"], flush=True)

    print("=== GERÇEK EĞİTİM ===", flush=True)
    shutil.rmtree(work / "tam", ignore_errors=True)
    run(data, work / "tam", out, SETTINGS)
    shutil.make_archive("/kaggle/working/sonuc", "zip", out)
    print("BİTTİ: /kaggle/working/sonuc.zip")


if __name__ == "__main__":
    main()
