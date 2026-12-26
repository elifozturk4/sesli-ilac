import json

from build_drug_list import DEFAULT_PATH, atc_group, main



def gtin13(body12: str) -> str:
    total = sum(int(d) * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(body12)))
    return body12 + str((10 - total % 10) % 10)


def test_build_from_two_titck_like_lists(tmp_path):
    a, b, c = gtin13("869111111111"), gtin13("869222222222"), gtin13("869333333333")
    ruhsatli = tmp_path / "ruhsatli.csv"
    ruhsatli.write_text(
        "RUHSATLI BEŞERİ TIBBİ ÜRÜNLER LİSTESİ\n"
        "SIRA NO;BARKOD;ÜRÜN ADI;ETKİN MADDE;ATC KODU\n"
        f"1;{a};PAROL 500 MG TABLET, 20 TABLET;parasetamol;N02BE01\n"
        f"2;{b};ILAC B;b maddesi;X\n"
        f"3;{b};ILAC B FARKLI AD;b maddesi;X\n"     # aynı dosyada çelişki -> alınmaz
        "4;123;BOZUK BARKOD;x;X\n", encoding="utf-8")
    skrs = tmp_path / "skrs.csv"
    skrs.write_text(
        "İlaç Adı;Barkod;ATC Kodu;ATC Adı\n"
        f"PAROL BASKA AD;{a};N02BE01;paracetamol\n"   # ilk dosya öncelikli -> ad korunur
        f"YENI ILAC;{c};A01;something\n", encoding="utf-8")
    out = tmp_path / "liste.json"
    main(["--input", str(ruhsatli), str(skrs), "--out", str(out)])

    data = json.loads(out.read_text(encoding="utf-8"))["ilaclar"]
    assert data[a] == {"ad": "PAROL 500 MG TABLET, 20 TABLET", "etkin": "parasetamol",
                       "grup": "ağrı kesici ve ateş düşürücü"}
    assert b not in data
    assert data[c] == {"ad": "YENI ILAC", "etkin": "something"}

    assert "grup" not in data[c]  # bozuk/eksik ATC kodu -> grup söylenmez
    assert len(data) == 2


def test_atc_group_prefers_longest_prefix_and_stays_silent_when_unsure():
    assert atc_group("J01DB01") == "antibiyotik"
    assert atc_group(" n02cc01\xa0") == "migren ilacı"
    assert atc_group("N02BE01") == "ağrı kesici ve ateş düşürücü"
    assert atc_group("G04BE03") is None  # bilinçli olarak sessiz
    assert atc_group("V03AB01") is None  # tabloda yok
    assert atc_group("C01CA24") is None and atc_group("C02KX01") is None
    assert atc_group("C01AA05") == "kalp ilacı" and atc_group("C02CA04") == "tansiyon ilacı"
    assert atc_group("J01") is None and atc_group("X") is None


def test_real_titck_list_shipped_with_app():
    data = json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))["ilaclar"]
    assert len(data) > 20000, "ilac_listesi.json TİTCK listesinden üretilmeli"
