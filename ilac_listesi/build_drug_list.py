"""TİTCK'nın resmi ilaç listelerinden GTIN (barkod) -> ilaç adı + etkin madde tablosu üretir.

Kaynaklar (titck.gov.tr, haftalık güncellenir):
  1. Ruhsatlı Beşeri Tıbbi Ürünler Listesi   -> titck.gov.tr/dinamikmodul/85   (ana kaynak)
  2. SKRS E-Reçete İlaç ve Diğer Farmasötik Ürünler Listesi -> titck.gov.tr/dinamikmodul/43 (tamamlayıcı)

    python build_drug_list.py --input ruhsatli.xlsx skrs.xlsx

Çıktı: uygulama/app/src/main/assets/ilac_listesi.json
    {"kaynaklar": [...], "olusturma": "...", "ilaclar": {"8699508010752": {"ad": "...", "etkin": "...", "grup": "..."}}}

Kurallar:
  - Dosyadaki tüm sayfalar taranır; "barkod" ve "ad" sütunu olan her sayfa okunur.
  - Önce verilen dosya önceliklidir: aynı barkod sonraki dosyada farklı adla geçerse ilk ad korunur.
  - AYNI dosyada aynı barkoda iki farklı ad düşerse o barkod tabloya ALINMAZ (belirsiz bilgi söylenmez).
  - Geçersiz barkodlar (GS1 kontrol hanesi tutmayan) atlanır.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import date
from pathlib import Path


DEFAULT_PATH = Path(__file__).resolve().parents[1] / "uygulama/app/src/main/assets/ilac_listesi.json"


def normalize_gtin(code: str) -> str:
    """GTIN-14'ü GTIN-13'e indirger (Türk barkodları 13 hanelidir: 869...)."""
    code = code.strip()
    return code[1:] if len(code) == 14 and code.startswith("0") else code


def gtin_is_valid(gtin: str) -> bool:
    """GS1 mod-10 kontrol hanesi doğrulaması (GTIN-8/12/13/14)."""
    if not gtin.isdigit() or len(gtin) not in (8, 12, 13, 14):
        return False
    digits = [int(c) for c in gtin]
    body, check = digits[:-1], digits[-1]
    total = sum(d * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(body)))
    return (10 - total % 10) % 10 == check


# ATC kodu öneki -> sesli söylenecek sade ilaç grubu. En uzun önek kazanır; None = bir şey söyleme.
# Tabloda olmayan kod için de bir şey söylenmez. Bu bir ilaç GRUBUDUR, kişinin kullanım nedeni değil.
ATC_GROUPS: dict[str, str | None] = {
    "A02": "mide asidi ve reflü ilacı", "A03": "mide ve bağırsak ilacı", "A04": "bulantı ve kusma ilacı",
    "A05": "safra ve karaciğer ilacı", "A06": "kabızlık ilacı", "A07": "ishal ve bağırsak ilacı",
    "A08": "zayıflama ilacı", "A09": "sindirim enzimi", "A10": "şeker hastalığı ilacı", "A11": "vitamin",
    "A12": "mineral takviyesi",
    "B01": "kan sulandırıcı", "B02": "kanamayı durduran ilaç", "B03": "kansızlık ilacı",
    "B05": "serum veya damar içi sıvı",
    "C01": "kalp ilacı", "C01CA": None,  # adrenalin kalemi alerji içindir, "kalp ilacı" denmez
    "C02": "tansiyon ilacı", "C02KX": None,  # akciğer tansiyonu ilaçları
    "C03": "idrar söktürücü", "C05": "hemoroid ve damar ilacı",
    "C07": "tansiyon ve kalp ilacı", "C08": "tansiyon ve kalp ilacı", "C09": "tansiyon ve kalp ilacı",
    "C10": "kolesterol ve kan yağı ilacı",
    "D01": "cilt mantarı ilacı", "D06": "cilt enfeksiyonu ilacı", "D07": "cilt için kortizonlu ilaç",
    "D08": "antiseptik", "D10": "sivilce ilacı",
    "G01": "kadın hastalıkları enfeksiyon ilacı", "G03": "hormon ilacı", "G04B": "idrar yolları ilacı",
    "G04BE": None, "G04C": "prostat ilacı",
    "H02": "kortizonlu ilaç", "H03": "tiroit ilacı",
    "J01": "antibiyotik", "J02": "mantar ilacı", "J04": "tüberküloz ve benzeri enfeksiyon ilacı",
    "J05": "virüs ilacı", "J06": "bağışıklık serumu", "J07": "aşı",
    "L01": "kanser ilacı", "L02": "hormon tedavisi ilacı", "L03": "bağışıklık sistemini uyaran ilaç",
    "L04": "bağışıklık sistemini baskılayan ilaç",
    "M01A": "ağrı kesici ve iltihap giderici", "M01AX": None, "M02": "kas ve eklem ağrısı ilacı",
    "M03": "kas gevşetici", "M04": "gut ilacı", "M05": "kemik hastalığı ilacı",
    "N01": "uyuşturma ve anestezi ilacı", "N02A": "güçlü ağrı kesici", "N02B": "ağrı kesici",
    "N02BE": "ağrı kesici ve ateş düşürücü", "N02BF": "sara ve sinir ağrısı ilacı", "N02C": "migren ilacı",
    "N03": "sara ve sinir ağrısı ilacı", "N04": "Parkinson ilacı", "N05A": "ruh sağlığı ilacı",
    "N05B": "kaygı giderici", "N05C": "uyku ilacı", "N06A": "depresyon ve kaygı ilacı",
    "N06D": "unutkanlık ilacı",
    "P01": "parazit ilacı", "P02": "bağırsak kurdu ilacı", "P03": "uyuz ve bit ilacı",
    "R01": "burun ilacı", "R02": "boğaz ilacı", "R03": "astım ve nefes darlığı ilacı",
    "R05": "öksürük ve soğuk algınlığı ilacı", "R06": "alerji ilacı",
    "S01": "göz ilacı", "S02": "kulak ilacı", "S03": "göz ve kulak ilacı",
    "V08": "tetkiklerde kullanılan kontrast madde",
}


def atc_group(code: str) -> str | None:
    """Tam (7 haneli) ATC kodundan sade grup adı; kod bozuk veya grup belirsizse None."""
    code = code.strip().upper()
    if not re.fullmatch(r"[A-Z]\d\d[A-Z]{2}\d\d", code):
        return None
    for length in (5, 4, 3):
        if code[:length] in ATC_GROUPS:
            return ATC_GROUPS[code[:length]]
    return None


def _norm(h: str) -> str:
    h = str(h or "").replace("İ", "I").replace("ı", "i").upper()
    return " ".join(h.translate(str.maketrans("ÇĞÖŞÜ", "CGOSU")).split())


def _try(raw: bytes, enc: str) -> bool:
    try:
        raw.decode(enc)
        return True
    except UnicodeDecodeError:
        return False


def read_sheets(path: Path) -> list[tuple[str, list[list[str]]]]:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook  # pip install openpyxl
        wb = load_workbook(path, read_only=True, data_only=True)
        return [(ws.title, [["" if c is None else str(c) for c in row] for row in ws.iter_rows(values_only=True)])
                for ws in wb.worksheets]
    raw = path.read_bytes()
    text = next(raw.decode(e) for e in ("utf-8-sig", "cp1254", "latin-1") if _try(raw, e))
    delim = max(",;\t", key=text[:20000].count)
    return [(path.stem, list(csv.reader(text.splitlines(), delimiter=delim)))]


def find_header(rows: list[list[str]], barcode_col: str | None = None,
                name_col: str | None = None) -> tuple[int, int, int, int | None, int | None] | None:
    """(başlık satırı, barkod, ad, etkin madde, ATC kodu sütunu) veya None."""
    for r, row in enumerate(rows[:30]):
        heads = [_norm(c) for c in row]
        def is_barcode(h: str) -> bool:
            return h == _norm(barcode_col) if barcode_col else "BARKOD" in h

        def is_name(h: str) -> bool:
            return h == _norm(name_col) if name_col else (h in ("ILAC ADI", "URUN ADI", "AD", "ADI")
                                                          or "ILAC ADI" in h)

        b = next((i for i, h in enumerate(heads) if is_barcode(h)), None)
        n = next((i for i, h in enumerate(heads) if is_name(h)), None)
        if b is not None and n is not None:
            e = next((i for i, h in enumerate(heads) if h.startswith("ETKIN MADDE")), None)
            if e is None:  # SKRS listesinde etkin madde yerine ATC adı (İngilizce) var
                e = next((i for i, h in enumerate(heads) if h == "ATC ADI"), None)
            a = next((i for i, h in enumerate(heads) if h == "ATC KODU"), None)
            return r, b, n, e, a
    return None


def build(sources: list[tuple[list[list[str]], int, int, int | None, int | None]]):
    """sources: [(satırlar, barkod_sütunu, ad_sütunu, etkin_sütunu, atc_sütunu)] öncelik sırasıyla."""
    out: dict[str, dict[str, str]] = {}
    stats = {"atlanan_satir": 0, "celiskili_barkod": 0, "eklenen": []}
    for rows, b, n, e, a in sources:
        local: dict[str, dict[str, str]] = {}
        conflicts: set[str] = set()
        for row in rows:
            if len(row) <= max(b, n):
                continue
            code = normalize_gtin(row[b].strip().split(".")[0])
            name = " ".join(row[n].split())
            if not name or not gtin_is_valid(code):
                stats["atlanan_satir"] += 1
                continue
            rec = {"ad": name}
            if e is not None and len(row) > e and row[e].strip():
                rec["etkin"] = " ".join(row[e].split())
            if a is not None and len(row) > a and (group := atc_group(row[a])):
                rec["grup"] = group
            if code in local and local[code]["ad"] != name:
                conflicts.add(code)
            local.setdefault(code, rec)
        for c in conflicts:
            local.pop(c)
        stats["celiskili_barkod"] += len(conflicts)
        added = 0
        for code, rec in local.items():
            if code not in out:
                out[code] = rec
                added += 1
        stats["eklenen"].append(added)
    return out, stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+", type=Path, help="Öncelik sırasıyla CSV/Excel dosyaları")
    ap.add_argument("--out", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--barcode-col")
    ap.add_argument("--name-col")
    args = ap.parse_args(argv)

    sources, used = [], []
    for path in args.input:
        for title, rows in read_sheets(path):
            h = find_header(rows, args.barcode_col, args.name_col)
            if h is None:
                continue
            hr, b, n, e, a = h
            sources.append((rows[hr + 1:], b, n, e, a))
            used.append(f"{path.name} / {title}")
    if not sources:
        raise SystemExit("Barkod / ilaç adı sütunları bulunamadı; --barcode-col ve --name-col verin.")

    mapping, stats = build(sources)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "kaynaklar": used, "olusturma": date.today().isoformat(), "ilaclar": mapping,
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for u, a in zip(used, stats["eklenen"]):
        print(f"  {u}: {a} yeni barkod")
    print(f"{len(mapping)} ilaç yazıldı -> {args.out}  "
          f"(atlanan satır: {stats['atlanan_satir']}, çelişkili barkod: {stats['celiskili_barkod']})")


if __name__ == "__main__":
    main()
