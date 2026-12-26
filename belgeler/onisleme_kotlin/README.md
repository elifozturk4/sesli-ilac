# Ön işleme kıyası (Kotlin ve Python)

Aynı fotoğrafı iki kodla 416×416 yapar (telefondaki `fillModelInput` ve eğitimdeki yöntem), ikisini de modele verir
ve modelin kararının değişip değişmediğini sayar. Sonuçlar `sonuc.json` içindedir.

## Gerekenler

- JDK 17, Android SDK (`uygulama/local.properties` içinde `sdk.dir=...`)
- Python paketleri: `pip install numpy opencv-python torch torchvision Pillow`
- Model: `belgeler/v6-sonuclari/weights/birlesik.onnx`. `.gitignore` `.onnx` dosyalarını dışarıda bırakır; dosya yoksa
  `sunum/colab_ek.zip` içindeki `birlesik.onnx` aynı dosyadır, oraya kopyalayın.
- Fotoğraflar: `images/<bölme>/` ve `labels/<bölme>/` (YOLO biçimi) içeren bir klasör. Kutu ve karekod kümelerini
  `egitim/prepare_public_data.py` hazırlar. Kendi fotoğraflarımın bu biçimdeki kopyası projede yoktur.

## Çalıştırma

1. Kotlin kodunu derleyin (`Main.kt` testlerle birlikte derlenir, uygulamaya girmez):

```
cd uygulama
gradlew testReleaseUnitTest
```

2. Proje kökünde: küme klasörü, bölme, sınıf (0 = ilaç kutusu, 1 = karekod), kamera dönüşü.

```
python belgeler/onisleme_kotlin/onisleme.py VERI/kutu test 0 90
python belgeler/onisleme_kotlin/onisleme.py VERI/karekod test 1 90
```

`map.py` mAP hesabını içerir; `onisleme.py` onu kullanır.
