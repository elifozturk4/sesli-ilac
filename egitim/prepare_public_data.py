"""Hazır veri setlerini YOLO biçimine hazırlar (iki ayrı tek sınıflı set).

    python prepare_public_data.py --barber BarBeR_Dataset_v02.zip \
        --boxes MedicineBoxes.v1i.yolov8.zip --out C:/Users/<ad>/dev/ilac-data

Neden iki ayrı set: BarBeR'de kutular, MedicineBoxes'ta karekodlar işaretli değil. Tek sette
birleştirmek, işaretsiz nesneleri modele "arka plan" diye öğretirdi.

  <out>/karekod : BarBeR (CC BY-NC-SA 4.0). Kare 2B kodlar (DataMatrix, QR, Aztec) -> "karekod".
                  Yalnız diğer barkodları içeren bir örneklem boş etiketle (negatif) eklenir.
  <out>/kutu    : MedicineBoxes (CC BY 4.0). 41 sınıfın tümü -> "ilac_kutusu". Resmi bölme KULLANILMAZ:
                  test görüntüleri eğitimdeki videoların kareleriydi. İlaca göre yeniden bölünür
                  (bir ilacın tüm görüntüleri aynı bölmede); val/test'te kaynak başına tek kopya.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import random
import re
import zipfile
from pathlib import Path, PurePosixPath

SQUARE_2D = {"DATAMATRIX", "QR", "AZTEC"}
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def to_yolo(xs: list[float], ys: list[float], w: int, h: int) -> str | None:
    """Çokgen köşeleri -> görüntü sınırına kırpılmış YOLO satırı (sınıf 0); alan yoksa None."""
    x0, x1 = max(0.0, min(xs)), min(float(w), max(xs))
    y0, y1 = max(0.0, min(ys)), min(float(h), max(ys))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def safe_stem(stem: str, used: set[str]) -> str:
    """Kaggle bazı karakterleri ("[" gibi) reddeder; ad sadeleştirilir ve benzersiz tutulur."""
    base = re.sub(r"[^A-Za-z0-9._-]", "_", stem)
    name, i = base, 1
    while name.lower() in used:
        name, i = f"{base}_{i}", i + 1
    used.add(name.lower())
    return name


def split_groups(groups: dict[str, list[str]], seed: int) -> dict[str, str]:
    """Aynı gruptaki görüntüler aynı bölmeye düşer. {görüntü: bölme}"""
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total, done, out = sum(map(len, groups.values())), 0, {}
    for key in keys:
        limit = 0.0
        for name, ratio in SPLITS:
            limit += ratio
            if done < limit * total - 1e-9:
                break
        for image in groups[key]:
            out[image] = name
        done += len(groups[key])
    return out


def product_key(labels: list[str], stem: str) -> str:
    """Görüntünün ilacı (doz ve yazım farkları birleştirilir). Yalnız "box" etiketliyse dosya ön eki."""
    products = [x for x in labels if x != "box"]
    if not products:
        return re.split(r"\d", stem)[0].strip("_- ").lower()
    name = re.split(r"\d", max(sorted(set(products)), key=products.count))[0].strip("_- ").lower()
    for prefix, group in (("hametan", "hametan"), ("apodo", "apodorm"), ("majezik", "majezik"), ("oxy", "oxy")):
        if name.startswith(prefix):
            return group
    return name


def write_yaml(root: Path, name: str) -> None:
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: 1\nnames: ['{name}']\n", encoding="utf-8")


def prepare_karekod(archive: Path, out: Path, negatives: int, max_side: int, seed: int) -> dict:
    from PIL import Image, ImageOps

    with zipfile.ZipFile(archive) as z:
        files = {PurePosixPath(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}
        regions: dict[str, list] = collections.defaultdict(list)
        source: dict[str, str] = {}
        for n in z.namelist():
            if not n.endswith(".json"):
                continue
            data = json.loads(z.read(n).decode("utf-8-sig"))
            for entry in data.get("_via_img_metadata", data).values():
                regs = entry.get("regions", [])
                regs = list(regs.values()) if isinstance(regs, dict) else regs
                regions[entry["filename"]] += regs
                source.setdefault(entry["filename"], PurePosixPath(n).stem)

        def kind(r: dict) -> str:
            return str(r.get("region_attributes", {}).get("Type", "")).upper()

        positive = sorted(f for f in regions if f in files and any(kind(r) in SQUARE_2D for r in regions[f]))
        others = sorted(set(f for f in regions if f in files) - set(positive))
        chosen = positive + random.Random(seed).sample(others, min(negatives, len(others)))

        # Aynı kaynakta aynı kod içeriği = büyük olasılıkla aynı nesnenin başka karesi -> aynı bölme
        groups: dict[str, list[str]] = collections.defaultdict(list)
        for f in chosen:
            texts = (str(r.get("region_attributes", {}).get("String", "")) for r in regions[f])
            text = next((t for t in texts if t not in ("", "-1")), "")
            groups[f"{source[f]}|{text or f}"].append(f)
        split = split_groups(groups, seed)

        stats: collections.Counter = collections.Counter()
        used: set[str] = set()
        for f in chosen:
            part = split[f]
            image = Image.open(io.BytesIO(z.read(files[f])))
            stats["exif_dondurme"] += image.getexif().get(274, 1) != 1
            image = ImageOps.exif_transpose(image)  # etiketler döndürülmüş (görünen) düzende
            w, h = image.size
            lines: list[str] = []
            for r in regions[f]:
                shape = r["shape_attributes"]
                if kind(r) in SQUARE_2D and shape.get("name") == "polygon":
                    line = to_yolo(shape["all_points_x"], shape["all_points_y"], w, h)
                    if line and line not in lines:
                        lines.append(line)
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side))
            stem = safe_stem(PurePosixPath(f).stem, used)
            for sub in ("images", "labels"):
                (out / sub / part).mkdir(parents=True, exist_ok=True)
            image.save(out / "images" / part / f"{stem}.jpg", quality=92)  # EXIF yazılmaz
            (out / "labels" / part / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            stats[f"{part}_gorsel"] += 1
            stats[f"{part}_kutu"] += len(lines)
            stats[f"{part}_datamatrix_gorsel"] += any(kind(r) == "DATAMATRIX" for r in regions[f])
    write_yaml(out, "karekod")
    return dict(sorted(stats.items()))


def prepare_kutu(archive: Path, out: Path, seed: int) -> dict:
    stats: collections.Counter = collections.Counter()
    copies: dict[str, list[str]] = collections.defaultdict(list)  # kaynak -> artırılmış kopyaları
    labels_of: dict[str, list[str]] = collections.defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        yaml = z.read("data.yaml").decode("utf-8")
        names = [x.strip(" '\"") for x in yaml.split("names: [")[1].split("]")[0].split(",")]

        def rows(image: str) -> list[list[str]]:
            folder, stem = PurePosixPath(image).parts[0], PurePosixPath(image).stem
            return [r.split() for r in z.read(f"{folder}/labels/{stem}.txt").decode("utf-8").splitlines() if r.strip()]

        for n in sorted(z.namelist()):
            parts = PurePosixPath(n).parts
            if len(parts) == 3 and parts[1] == "images":
                source = PurePosixPath(n).stem.split(".rf.")[0]
                copies[source].append(n)
                labels_of[source] += [names[int(r[0])] for r in rows(n)]

        groups: dict[str, list[str]] = collections.defaultdict(list)
        for source in sorted(copies):
            groups[product_key(labels_of[source], source)].append(source)
        split = split_groups(groups, seed)

        used: set[str] = set()
        for source, part in split.items():
            for n in copies[source] if part == "train" else copies[source][:1]:
                lines: list[str] = []
                for row in rows(n):
                    values = [float(v) for v in row[1:]]
                    if len(values) == 4:  # kutu: merkez, boyut
                        cx, cy, bw, bh = values
                        xs, ys = [cx - bw / 2, cx + bw / 2], [cy - bh / 2, cy + bh / 2]
                    else:  # çokgen
                        xs, ys = values[0::2], values[1::2]
                    line = to_yolo([x * 1000 for x in xs], [y * 1000 for y in ys], 1000, 1000)
                    if line and line not in lines:
                        lines.append(line)
                for sub in ("images", "labels"):
                    (out / sub / part).mkdir(parents=True, exist_ok=True)
                name = safe_stem(PurePosixPath(n).stem, used)
                (out / "images" / part / f"{name}.jpg").write_bytes(z.read(n))
                (out / "labels" / part / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
                stats[f"{part}_gorsel"] += 1
                stats[f"{part}_kutu"] += len(lines)
    write_yaml(out, "ilac_kutusu")
    ilaclar = {part: sorted(k for k, v in groups.items() if split[v[0]] == part) for part, _ in SPLITS}
    return {**dict(sorted(stats.items())), "kaynak_gorsel": len(copies), "ilac_gruplari": ilaclar}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--barber", type=Path, required=True)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--negatives", type=int, default=600, help="boş etiketli BarBeR görüntüsü sayısı")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} boş değil; başka bir klasör verin.")
    report = {
        "seed": a.seed, "negatives": a.negatives, "max_side": a.max_side,
        "karekod": prepare_karekod(a.barber, a.out.resolve() / "karekod", a.negatives, a.max_side, a.seed),
        "kutu": prepare_kutu(a.boxes, a.out.resolve() / "kutu", a.seed),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (a.out / "rapor.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
