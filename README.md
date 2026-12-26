# Sesli İlaç (Akıllı İlaç Tanıma)

Görme engelli ve yaşlı kullanıcılar için Android uygulaması: ilaç kutusundaki GS1 DataMatrix karekodunu okur;
ilacın adını, grubunu ve son kullanma tarihini sesle söyler. Kamerayı kutuya yönlendirmek için telefonda
çalışan bir YOLO11n modeli (sınıflar: ilaç kutusu, karekod) kullanır. İnternet gerekmez. Teşhis veya tıbbi tavsiye vermez.

<p align="center">
  <img src="belgeler/resimler/karekod.jpg" width="19%" alt="Kamera ekranı: karekodun çevresinde çerçeve">
  <img src="belgeler/resimler/okundu.jpg" width="19%" alt="Karekod okundu: ilaç adı, grubu ve son kullanma tarihi">
  <img src="belgeler/resimler/ilaclarim.jpg" width="19%" alt="İlaçlarım listesi">
  <img src="belgeler/resimler/detay.jpg" width="19%" alt="İlaç detayı">
  <img src="belgeler/resimler/silme.jpg" width="19%" alt="İlacı silme onayı">
</p>

Soldan sağa: karekodun bulunması, okunan ilaç, "İlaçlarım" listesi, ilaç detayı, silme onayı (telefondan alınmış ekran görüntüleri).

## Ne yapar

- Kutu kameraya gösterilince sesle yönlendirir ("biraz sola", "kutuyu çevirin").
- Karekod okununca bip sesi verir; ilacın adını, grubunu, son kullanma tarihini ve tarihin geçip geçmediğini söyler.
- Okunan ilacı telefondaki "İlaçlarım" listesine kaydeder. Listede bilgi yalnız "Sesli dinle"ye basılınca okunur.
- TalkBack açıkken iki parmakla kaydırınca kayıtlı ilaçlar arasında gezilir.

## Klasörler

| Klasör | İçindekiler |
|---|---|
| `uygulama/` | Kotlin uygulaması. Mantık `app/src/main/kotlin/com/akilliilac/core`, Android kısmı `.../app`, testler `app/src/test` |
| `egitim/` | Veri hazırlama (`prepare_public_data.py`), Kaggle eğitimi (`kaggle_train.py`), model karşılaştırması. `v6/`: uygulamadaki modelin eğitim betiği ve yanlış alarm analizi; `kaggle_train_v7.py`: kendi fotoğraflarım çıkarılarak yapılan deneme |
| `ilac_listesi/` | TİTCK listelerinden barkod → ilaç adı tablosu |
| `ses/` | Önceden kaydedilen cümleler ve Lily (Supertonic 3) ses üretimi |
| `belgeler/` | Sunum notları, grafikler, ölçüm betikleri ve sonuçları, ekran görüntüleri (`resimler/`) |
| `sunum/` | Colab defteri ve defterin istediği dosyalar (`colab_ek.zip`: model, eğitim günlüğü, beş örnek fotoğraf) |

Bu depoda olmayanlar: kendi çektiğim eğitim ve test fotoğrafları, veri setlerinin kendisi, eğitim çıktıları ve hazır APK'lar.
Kendi fotoğraflarımı kullanan betikler (`belgeler/esdeger_testi.py`, `belgeler/kosul_testi.py` gibi) bu yüzden yalnız okunmak içindir.

## Derleme ve test

`uygulama/local.properties` içine Android SDK yolu yazılır (`sdk.dir=...`). Klasör yolu Türkçe harf içerdiği için
`gradle.properties` içinde `android.overridePathCheck=true` satırı gerekir; silmeyin.

```
cd uygulama
gradlew testReleaseUnitTest assembleRelease
```

Python testleri (proje kökünde):

```
pip install -r requirements.txt
python -m pytest
```

## Model

Uygulamadaki model (`karekod_yolo.tflite`) ve sonuçları: `belgeler/uygulamadaki_model_sonuclari.json`.
Uygulamadaki modeli `egitim/v6/kaggle_train_v6.py` eğitti. `egitim/kaggle_train.py` ondan ayrı bir denemedir ve iki değişiklik içerir (karton ambalaj
olumsuz örnekleri, Open Images sınıflarının dengeli seçimi). Bu betikle eğitilen model gerçek ilaç kutusunu
daha az bulduğu için uygulamaya konmadı. v7 (kendi fotoğraflarım eğitimde yok) ile SSDLite ve RT-DETR denemeleri de
uygulamaya konmadı; sonuçları final raporundadır.

`belgeler/grafikler/` önceki eğitim turlarından ve model karşılaştırmasından kalmadır.

## Veri setleri ve lisanslar

MedicineBoxes (Roboflow, CC BY 4.0), BarBeR (CC BY-NC-SA 4.0), Freiburg Groceries (lisansı kontrol edilecek),
COCO val2017, Open Images V7 (görseller CC BY 2.0, etiketler CC BY 4.0), Grocery Store Dataset (MIT, yalnız son
betikte), TİTCK ilaç listesi.

Ses kayıtları yapay zekâ ile üretilmiştir (Supertonic 3, OpenRAIL-M lisansı).

## Gizlilik

Uygulama yalnız kamera ve titreşim izni ister, internet izni yoktur. Görüntüler ve ilaç kayıtları telefondan çıkmaz.

## Sınırlar

Model dikdörtgen bazı eşyaları ilaç kutusu sanabilir. İlacın kimliği yalnız karekoddan okunur.
