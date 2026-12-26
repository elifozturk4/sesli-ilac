# Sunum notları: Flutter / Kotlin ve YOLO model seçimi

## 1. Neden önce Flutter, sonra Kotlin?

Uygulamanın ilk sürümünü Flutter ile yazdık ve çalışır hale getirdik. Ardından "Kotlin ile daha hızlı olur mu?" sorusunu tahminle değil ölçümle cevaplamak için aynı modeli kullanan iki küçük deneme uygulaması hazırladık ve Samsung J7 Prime telefonda çalıştırdık.

| Ölçüm (100 karenin ortanca değeri) | Flutter | Kotlin |
|---|---|---|
| Görüntü ön işleme | 119 ms | 52 ms |
| Model tahmini | 639 ms | 460 ms |
| Bir karenin toplam süresi | 761 ms | 514 ms |
| Bellek kullanımı | 94 MB | 51 MB |
| Deneme uygulamasının APK boyutu (32 bit) | 18,3 MB | 5,8 MB |

Bu yüzden Kotlin'e geçtik: eski ve zayıf telefonda daha hızlı çalışıyor, daha az bellek kullanıyor ve APK daha küçük. Uygulamayı denerken de karekodu bulup okumanın daha hızlı olduğunu gördük. Model aynı kaldı; yönlendirme ve karekod kurallarının aynı sonucu verdiğini ortak test örnekleriyle doğruladık.

Dürüst sınırlar: her uygulama için tek ölçüm yapıldı, deneme uygulamaları küçüktü ve model tahmin süresindeki farkın bir kısmı ayarlardan veya telefonun ısınmasından gelmiş olabilir. Kotlin sürümü yalnız Android'de çalışır.

## 2. Hangi YOLO modellerini karşılaştırdık?

Beş modeli aynı veriyle ve aynı ayarlarla eğitip aynı test kümelerinde ölçtük. Doğruluk değerleri ilaç kutusu ve karekod testlerinin ortalamasıdır.

| Model | Parametre (milyon) | mAP50 | mAP50-95 | Süre |
|---|---|---|---|---|
| YOLOv8n (temel) | 3,1 | %95,8 | %79,5 | 69 ms |
| YOLOv10n | 2,7 | %96,5 | %77,9 | 72 ms |
| **YOLO11n (seçilen)** | 2,6 | %96,9 | %80,2 | 76 ms |
| YOLO11s | 9,4 | %96,3 | %80,2 | 142 ms |
| YOLO26n | 2,5 | %96,5 | %80,5 | 78 ms |

Süreler bilgisayar işlemcisinde ölçüldü, telefon hızı değildir.

## 3. Neden YOLO11n?

- Küçük bir model olduğu için telefonda internetsiz çalışabiliyor.
- mAP50 değeri en yüksek olan model bu (%96,9).
- YOLO11s yaklaşık 3,6 kat büyük ve iki kat yavaş, ama daha doğru çıkmadı.
- Küçük modeller arasındaki farklar çok az ve her model bir kez eğitildi. Bu yüzden "en iyi model" demiyoruz. mAP50-95'te YOLO26n biraz daha yüksek (%80,5). Telefon için küçük olan YOLO11n ile başladık ve karşılaştırmada onu değiştirmeyi gerektiren belirgin bir üstünlük görmedik.

## 4. Neden tek birleşik model?

İlaç kutusu ve karekod için ayrı modeller de eğittik. İki sınıflı tek model onlara yakın sonuç verdi (testte mAP50: kutu %96,7, karekod %97,0) ve telefonda tek model çalıştırmak yetiyor. Model karekodu bulup kullanıcıyı yönlendiriyor; karekodun içindeki bilgiyi Google ML Kit kütüphanesi çözüyor.

## Hocanın sorabileceği kısa sorular

**"Flutter yetmiyor muydu?"** Çalışıyordu, ama hedefimiz eski telefonlarda da akıcı çalışması. Ölçümde Kotlin daha hızlı ve hafif çıktı.

**"Neden daha büyük model kullanmadınız?"** YOLO11s'i denedik; iki kat yavaştı ve doğruluğu artırmadı.

**"En zayıf nokta ne?"** İlaçlarda kullanılan DataMatrix karekodu verimizde az. Testte DataMatrix bulma oranı %84,6 (33/39).
