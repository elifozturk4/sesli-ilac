"""v7 deneyi: v6 ile aynı eğitim, tek fark kendi telefon fotoğrafları eğitime HİÇ girmez (hepsi test olur).

Ayrı kutu ve karekod modelleri yeniden eğitilmez, v6'nınkiler kullanılır: onlar kendi fotoğrafları zaten görmedi
ve sözde etiketler böylece aynı kalır. Yalnız birleşik model yeniden eğitilir.

Kaggle not defterinde (GPU ve İnternet açık; ilac-data-v2 ile bu dosyanın veri seti ekli):

    !pip install -q ultralytics
    import glob; betik = glob.glob('/kaggle/input/**/kaggle_train_v7.py', recursive=True)[0]
    !python {betik}

Aynı klasörde kaggle_train_v6.py, kutu.pt, karekod.pt, onceki.pt (uygulamadaki v6 modeli) ve benim/ bulunmalıdır.
Çıktı: /kaggle/working/sonuc.zip. ozet.json içinde "benim_egitim_kopyasi" 0 olmalıdır.
"""
import shutil
from pathlib import Path

import kaggle_train_v6 as v6

HERE = Path(__file__).resolve().parent
OUT = Path("/kaggle/working/sonuc")


def main() -> None:
    v6.OWN_REPEAT = 0  # add_own her fotoğrafı 0 kez ekler
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "weights").mkdir(parents=True)
    for name in v6.CLASS_OF:  # v6.run, weights içinde duran modeli yeniden eğitmez
        shutil.copy2(HERE / f"{name}.pt", OUT / "weights" / f"{name}.pt")
    v6.main()


if __name__ == "__main__":
    main()
